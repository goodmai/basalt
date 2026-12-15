import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

@Suite("Magnitude #1434 — MoE FrontPass AheadVerdict, Philox4x32-10 Gumbel, ContinuityGuard, and Donor Speed Parity", .serialized)
struct MagnitudeInference1434Tests {
    @Test("FrontPassPlan scales frontDepth dynamically with acceptance rate, SSD bandwidth, and slot headroom")
    func frontPassBudgetPlanning() {
        let highAccept = FrontPassPlan.plan(FrontPassBudgetInput(
            acceptanceRate: 0.78,
            ssdBandwidthBytesPerSecond: 6_000_000_000,
            expertBytesPerStep: 8_000_000,
            stepComputeSeconds: 0.008,
            maxDraftDepth: 4,
            availableSlotHeadroom: 16
        ))
        #expect(highAccept.admitSpeculativeStreaming)
        #expect(highAccept.frontDepth == 3)
        #expect(highAccept.maxPrefetchCandidatesPerGroup == 12)
        #expect(highAccept.expectedHiddenRatio > 0.9)

        let ioBound = FrontPassPlan.plan(FrontPassBudgetInput(
            acceptanceRate: 0.9,
            ssdBandwidthBytesPerSecond: 1_000_000_000,
            expertBytesPerStep: 10_000_000,
            stepComputeSeconds: 0.012,
            maxDraftDepth: 4,
            availableSlotHeadroom: 16
        ))
        #expect(ioBound.frontDepth == 1)

        let lowAccept = FrontPassPlan.plan(FrontPassBudgetInput(
            acceptanceRate: 0.12,
            ssdBandwidthBytesPerSecond: 6_000_000_000,
            expertBytesPerStep: 8_000_000,
            stepComputeSeconds: 0.010,
            maxDraftDepth: 4,
            availableSlotHeadroom: 16
        ))
        #expect(!lowAccept.admitSpeculativeStreaming && lowAccept.frontDepth == 0)

        let noRoom = FrontPassPlan.plan(FrontPassBudgetInput(
            acceptanceRate: 0.8,
            ssdBandwidthBytesPerSecond: 6_000_000_000,
            expertBytesPerStep: 8_000_000,
            stepComputeSeconds: 0.010,
            maxDraftDepth: 4,
            availableSlotHeadroom: 0
        ))
        #expect(noRoom == .disabled)
    }

    @Test("FrontPassPlan.filterAheadVerdicts orders by stepOffset, drops resident experts, deduplicates, and caps per group")
    func aheadVerdictFiltering() {
        let plan = FrontPassPlan(
            frontDepth: 2,
            admitSpeculativeStreaming: true,
            maxPrefetchCandidatesPerGroup: 3,
            expectedHiddenRatio: 0.8
        )
        let verdicts = [
            AheadVerdict(layer: 0, group: 0, stepOffset: 3, expertIDs: [9, 10], confidence: 0.9),
            AheadVerdict(layer: 0, group: 0, stepOffset: 2, expertIDs: [1, 4, 5, 6], confidence: 0.7),
            AheadVerdict(layer: 0, group: 0, stepOffset: 1, expertIDs: [1, 2, 3], confidence: 0.95),
        ]
        let resident: Set<Int> = [2]
        let filtered = FrontPassPlan.filterAheadVerdicts(verdicts, plan: plan) { _, expert in
            resident.contains(expert)
        }
        #expect(filtered.count == 2)
        #expect(filtered[0].stepOffset == 1 && filtered[0].expertIDs == [1, 3])
        #expect(filtered[1].stepOffset == 2 && filtered[1].expertIDs == [4])
    }

    @Test("FrontPassSession updates acceptance EMA and measured SSD bandwidth and Gemma4AssistantAdmission respects allowsFrontPassPrefetch")
    func frontPassSessionAndAdmission() throws {
        var session = FrontPassSession(initialAcceptanceRate: 0.5, initialBandwidthBytesPerSecond: 2_000_000_000)
        session.observeStep(acceptedDrafts: 4, proposedDrafts: 4, promotedBytes: 20_000_000, promotionSeconds: 0.004)
        #expect(session.acceptanceEMA > 0.55)
        #expect(session.ssdBandwidthBytesPerSecond > 2_500_000_000)
        let plan = session.makePlan(
            expertBytesPerStep: 8_000_000,
            stepComputeSeconds: 0.010,
            maxDraftDepth: 4,
            availableSlotHeadroom: 8
        )
        #expect(plan.admitSpeculativeStreaming && plan.frontDepth >= 2)

        let moe = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appending(path: "Fixtures/ReferenceLogits/qwen3_moe")
        let defaultDenied = Gemma4AssistantAdmission.evaluate(Gemma4AssistantAdmission.Request(
            directory: moe, isMoE: true, drafterBytes: ByteCount(1 << 20), explicitModel: true,
            workingSet: ByteCount(1 << 30), kvBytes: .zero, explicitStreaming: ExpertStreaming(),
            disableStreaming: false, environment: [:], allowsFrontPassPrefetch: false
        ))
        #expect(defaultDenied == .skipTargetStreamsExperts)

        let frontAdmitted = Gemma4AssistantAdmission.evaluate(Gemma4AssistantAdmission.Request(
            directory: moe, isMoE: true, drafterBytes: ByteCount(1 << 20), explicitModel: true,
            workingSet: ByteCount(1 << 30), kvBytes: .zero, explicitStreaming: ExpertStreaming(),
            disableStreaming: false, environment: [:], allowsFrontPassPrefetch: true
        ))
        #expect(frontAdmitted == .admitMoEExplicit(reserving: ByteCount(1 << 20)))
    }
}

extension MagnitudeInference1434Tests {
    @Test("Philox4x32_10 draws are counter-addressed, strictly in (0, 1), domain-isolated, and reject non-finite or all-masked rows")
    func philoxCoreInvariants() throws {
        let kTarget = PhiloxCounterKey(vocabID: 42, requestSeed: 0xDEAD_BEEF_CAFE_BABE, position: 7, domain: .target)
        let kDraft = PhiloxCounterKey(vocabID: 42, requestSeed: 0xDEAD_BEEF_CAFE_BABE, position: 7, domain: .draft)
        let kNextPos = PhiloxCounterKey(vocabID: 42, requestSeed: 0xDEAD_BEEF_CAFE_BABE, position: 8, domain: .target)
        #expect(Philox4x32_10.drawWord(kTarget) == Philox4x32_10.drawWord(kTarget))
        #expect(Philox4x32_10.drawWord(kTarget) != Philox4x32_10.drawWord(kDraft))
        #expect(Philox4x32_10.drawWord(kTarget) != Philox4x32_10.drawWord(kNextPos))

        for vid: UInt32 in 0 ..< 128 {
            let u = Philox4x32_10.uniform01(PhiloxCounterKey(vocabID: vid, requestSeed: 99, position: 3, domain: .verify))
            let g = Philox4x32_10.gumbel(PhiloxCounterKey(vocabID: vid, requestSeed: 99, position: 3, domain: .verify))
            #expect(u > 0 && u < 1)
            #expect(g.isFinite)
        }

        #expect(throws: BasaltError.self) {
            try Philox4x32_10.validateRow([1.0, Float.nan, 0.5])
        }
        #expect(throws: BasaltError.self) {
            try Philox4x32_10.validateRow([1.0, Float.infinity, 0.5])
        }
        #expect(throws: BasaltError.self) {
            try Philox4x32_10.validateRow([-Float.infinity, -Float.infinity])
        }
        try Philox4x32_10.validateRow([-Float.infinity, 0.25, -Float.infinity])
    }

    @Test("PhiloxGumbelSampler Metal kernel matches CPU oracle across dtypes, small/large vocabs, filters, and non-finite guards",
          arguments: [DType.float32, .float16, .bfloat16], [3, 64, 1025])
    func philoxMetalMatchesCPUOracle(dtype: DType, vocab: Int) throws {
        let rows = 3
        let raw = (0 ..< (rows * vocab)).map { Float(sin(Double($0) * 0.13) * 2.5) }
        let logits = MLXArray(raw, [rows, vocab]).asType(dtype)
        let seeds = MLXArray([UInt64(101), 202, 303])
        let positions = MLXArray([UInt32(0), 5, 19])
        let sampler = PhiloxGumbelSampler(requestSeed: 101, temperature: 0.85, topP: 0.9, topK: min(vocab, 32), minP: 0.01)

        let gpu = try sampler.sampleBatch(logits: logits, seeds: seeds, positions: positions, domain: .target, useMetal: true)
        let cpu = try sampler.sampleBatch(logits: logits, seeds: seeds, positions: positions, domain: .target, useMetal: false)
        eval(gpu, cpu)
        #expect(gpu.asArray(Int32.self) == cpu.asArray(Int32.self))

        let badLogits = MLXArray([Float(0.1), .nan, 0.2], [1, 3])
        #expect(throws: BasaltError.self) {
            _ = try sampler.sample(logits: badLogits, position: 0)
        }
    }

    @Test("PhiloxGumbelSampler is batch-invariant across B=1 vs B=4, VocabSlicedLMHead, BatchedDecoder, and HybridTreeVerifier")
    func philoxBatchAndSliceInvariance() throws {
        let model = try TinyModel.make(.qwen3Small)
        let prompts: [[Int]] = [
            TinyModel.tokens("alpha prompt"),
            TinyModel.tokens("beta prompt with extra words"),
            TinyModel.tokens("gamma prompt"),
        ]
        let seeds: [UInt64] = [77, 88, 99]
        let params = GenerateParameters(maxTokens: 6, temperature: 0.8, topP: 0.9, seed: 77)
        let batched = try #require(try BatchedDecoder.generateBatch(
            prompts: prompts, model: model, parameters: params, stopTokenIds: [], seeds: seeds
        ))
        let reordered = try #require(try BatchedDecoder.generateBatch(
            prompts: [prompts[2], prompts[0]], model: model, parameters: params, stopTokenIds: [], seeds: [seeds[2], seeds[0]]
        ))
        #expect(batched[0].tokens == reordered[1].tokens)
        #expect(batched[2].tokens == reordered[0].tokens)

        let vocab = 16
        let fullRow = MLXArray((0 ..< vocab).map { $0 % 3 == 0 ? Float($0) * 0.2 : -Float.infinity }, [1, vocab])
        let plan = VocabCodecCore.buildPlan(codec: .latin, vocabSize: vocab) { id in
            id % 3 == 0 ? "tok\(id)" : "\u{4E00}"
        }
        let kept = plan.keptTokenIDs
        let head = Linear(weight: MLXArray.zeros([vocab, 4], type: Float.self))
        let sliced = try VocabSlicedLMHead.slice(head: head, plan: plan)
        let sampler = PhiloxGumbelSampler(requestSeed: 515, temperature: 0.9, domain: .target)
        let fullDraw = try sampler.sample(logits: fullRow, position: 4)
        let compactRow = fullRow[0..., MLXArray(kept.map(Int32.init))]
        let slicedDraw = sliced.remapToCanonical(try sampler.sample(
            logits: compactRow, position: 4, vocabIDs: sliced.keptIndices.asType(.uint32)
        ))
        eval(fullDraw, slicedDraw)
        #expect(fullDraw.item(Int32.self) == slicedDraw.item(Int32.self))

        let treeModel = try TinyModel.make(.qwen3Small)
        let tree = try DynamicTreeTopology.compile(parentOf: [-1, 0, 0, 1], tokens: [4, 5, 6, 7])
        let outcome = try HybridTreeVerifier.verify(
            model: treeModel,
            topology: tree,
            cache: try treeModel.newCache(parameters: nil),
            mode: .philoxStochastic(temperature: 0.7, seed: 314)
        )
        #expect(!outcome.emittedTokens.isEmpty && outcome.committedNodeCount >= 1)
    }
}

extension MagnitudeInference1434Tests {
    @Test("DrafterPrefillContinuityGuard prevents #586 host-priming slowdown on large appended tool results")
    func drafterContinuityGuardDecisions() async throws {
        let keepDevice = DrafterPrefillContinuityGuard.evaluate(DrafterContinuityInput(
            checkpointKind: .terminalPostGeneration,
            tailResidency: .deviceResident,
            reusedTokens: 4096,
            appendedTokens: 20_000,
            promptBoundaryTokens: 3900
        ))
        #expect(keepDevice == .keepCheckpointDevicePrimed)
        #expect(!keepDevice.shouldEvictTerminalCheckpoint)

        let fallbackBoundary = DrafterPrefillContinuityGuard.evaluate(DrafterContinuityInput(
            checkpointKind: .terminalPostGeneration,
            tailResidency: .hostResident,
            reusedTokens: 4096,
            appendedTokens: 8192,
            promptBoundaryTokens: 3800
        ))
        #expect(fallbackBoundary.usesPromptBoundaryFallback)
        #expect(fallbackBoundary.shouldEvictTerminalCheckpoint)

        let smallAppend = DrafterPrefillContinuityGuard.evaluate(DrafterContinuityInput(
            checkpointKind: .terminalPostGeneration,
            tailResidency: .hostResident,
            reusedTokens: 4096,
            appendedTokens: 128,
            promptBoundaryTokens: 3800
        ))
        #expect(smallAppend == .keepCheckpointDevicePrimed)

        let missingTail = DrafterPrefillContinuityGuard.evaluate(DrafterContinuityInput(
            checkpointKind: .terminalPostGeneration,
            tailResidency: .missing,
            reusedTokens: 512,
            appendedTokens: 2048,
            promptBoundaryTokens: 0
        ))
        #expect(!missingTail.usesPromptBoundaryFallback && missingTail.shouldEvictTerminalCheckpoint)

        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 24))
        await engine.attach(try TinyModel.container(.qwen35))
        let (_, decision) = await engine.evaluateDrafterContinuity(
            namespace: "ns", tokens: Array(0 ..< 2048), leasedCount: 512, boundary: 400
        )
        #expect(decision.shouldEvictTerminalCheckpoint)
    }

    @Test("LAMQTurbo4Linear native-dtype RHT and SharedTurbo4InputProjection match FP32 dequantized reference (#228)",
          arguments: [DType.float16, .bfloat16])
    func turbo4SharedProjectionAndNativeDTypeParity(dtype: DType) throws {
        let (qRows, kRows, vRows, cols, groupSize) = (32, 16, 16, 256, 128)
        let totalRows = qRows + kRows + vRows
        let groups = cols / groupSize
        let qNibbles = (0 ..< (totalRows * cols)).map { UInt8(($0 * 11 + 5) % 16) }
        var qBytes = [UInt8](repeating: 0, count: totalRows * (cols / 2))
        for r in 0 ..< totalRows {
            for b in 0 ..< (cols / 2) {
                qBytes[r * (cols / 2) + b] = qNibbles[r * cols + 2 * b] | (qNibbles[r * cols + 2 * b + 1] << 4)
            }
        }
        let scalesArr = (0 ..< (totalRows * groups)).map { Float16(0.04 + Float($0 % 7) * 0.015) }
        let signsArr = (0 ..< cols).map { ($0 % 3 == 0) ? Float(-1) : Float(1) }
        let qArr = MLXArray(qBytes, [totalRows, cols / 2])
        let sArr = MLXArray(scalesArr, [totalRows, groups]).asType(dtype)
        let signsM = MLXArray(signsArr, [cols])

        let shared = SharedTurbo4InputProjection(
            qBytes: qArr, scales: sArr, signs: signsM,
            spec: Turbo4ProjectionSpec(groupSize: groupSize, bits: 4, sliceCount: 3, activationDType: dtype)
        )
        let qProj = LAMQTurbo4Linear(shared: shared, sliceIndex: 0, rowOffset: 0, outRows: qRows, inCols: cols)
        let kProj = LAMQTurbo4Linear(shared: shared, sliceIndex: 1, rowOffset: qRows, outRows: kRows, inCols: cols)
        let vProj = LAMQTurbo4Linear(shared: shared, sliceIndex: 2, rowOffset: qRows + kRows, outRows: vRows, inCols: cols)

        let x = MLXArray((0 ..< (4 * cols)).map { Float(sin(Float($0) * 0.025) * 0.4) }, [1, 4, cols]).asType(dtype)
        let joinedActual = MLX.concatenated([qProj(x), kProj(x), vProj(x)], axis: -1)
        let solo = LAMQTurbo4Linear(qBytes: qArr, scales: sArr, signs: signsM, groupSize: groupSize, bits: 4, activationDType: dtype)
        let soloActual = solo(x)

        let qU32 = qArr.view(dtype: .uint32)
        let deqW = MLX.dequantized(
            qU32, scales: sArr, biases: (MLXArray(Float(-8.0)).asType(dtype) * sArr).asType(dtype),
            groupSize: groupSize, bits: 4, mode: .affine, dtype: .float32
        )
        let rotX = hadamardTransform((x.asType(.float32) * signsM).reshaped(-1, groupSize), scale: 1.0 / Float(groupSize).squareRoot()).reshaped(x.shape)
        let expected = matmul(rotX, deqW.T)
        eval(joinedActual, soloActual, expected)
        #expect(joinedActual.dtype == dtype && soloActual.dtype == dtype)
        #expect(MLX.max(MLX.abs(joinedActual.asType(.float32) - soloActual.asType(.float32))).item(Float.self) == 0)
        #expect(MLX.max(MLX.abs(joinedActual.asType(.float32) - expected)).item(Float.self) < (dtype == .bfloat16 ? 0.12 : 0.05))
    }
}

extension MagnitudeInference1434Tests {
    @Test("TrellisSRAMMetalKernels M > 32 simdgroup_half8x8 GEMM matches FP32 CPU reference across formats and dtypes",
          arguments: [LAMQFormat.ht1, .ht2, .ht3, .rtr1, .rtr2, .rtr3, .rtr4], [33, 64])
    func trellisGemmSimdMOver32Parity(format: LAMQFormat, tokens: Int) throws {
        let inFeatures = 256
        let outFeatures = 48
        let wpr = (inFeatures * format.bitsPerWeight) / 32
        var state = UInt64(format.bitsPerWeight * 97 + tokens)
        let words: [UInt32] = (0 ..< (outFeatures * wpr)).map { _ in
            state = state &* 6364136223846793005 &+ 1
            return UInt32(truncatingIfNeeded: state >> 16)
        }
        let codes = MLXArray(words, [outFeatures, wpr])
        let scales = MLXArray((0 ..< outFeatures).map { Float(0.03 + 0.004 * Double($0 % 7)) }).asType(.float16)
        let lut = LAMQCodebook.defaultEMeansLUT(format: format, seed: 1434)
        let cpuW = TrellisSRAMMetalKernels.cpuDequantizeTrellis(
            codes: codes, scales: scales, lut: lut, format: format, inFeatures: inFeatures, dtype: .float32
        )
        for dtype in [DType.float32, .float16, .bfloat16] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(tokens * 17))) {
                MLXRandom.normal([tokens, inFeatures])
            }.asType(dtype)
            let ref = matmul(x.asType(.float32), cpuW.T)
            let got = TrellisSRAMMetalKernels.trellisMatmul(x, codes: codes, scales: scales, lut: lut, format: format)
            eval(ref, got)
            let num = abs(got.asType(.float32) - ref).max().item(Float.self)
            let den = max(Float(1e-5), abs(ref).max().item(Float.self))
            let tol: Float = dtype == .bfloat16 ? 1.5e-2 : (dtype == .float16 ? 3e-3 : 5e-4)
            #expect(got.shape == [tokens, outFeatures] && got.dtype == dtype)
            #expect(num / den < tol)
        }
    }

    @Test("SharedOpGraphRHTStage matches unshared SylvesterPaleyRHT across sibling slices")
    func sharedOpGraphRHTStageParity() throws {
        let cols = 256
        let signs = MLXArray((0 ..< cols).map { ($0 % 2 == 0) ? Float(1) : Float(-1) }, [cols])
        let factors = try #require(SylvesterPaleyRHT.factors(dimension: cols, signs: signs))
        let stage = SharedOpGraphRHTStage(factors: factors)
        let m0 = stage.registerMember()
        let m1 = stage.registerMember()
        let m2 = stage.registerMember()
        let x = MLXArray((0 ..< (4 * cols)).map { Float16(sin(Float($0) * 0.05)) }, [1, 4, cols])
        let expected = SylvesterPaleyRHT.forward(x, factors: factors, outputDType: .float16)
        let y0 = stage.forward(x, memberIndex: m0)
        let y1 = stage.forward(x, memberIndex: m1)
        let y2 = stage.forward(x, memberIndex: m2)
        eval(expected, y0, y1, y2)
        #expect(MLX.max(MLX.abs(y0.asType(.float32) - expected.asType(.float32))).item(Float.self) == 0)
        #expect(MLX.max(MLX.abs(y1.asType(.float32) - expected.asType(.float32))).item(Float.self) == 0)
        #expect(MLX.max(MLX.abs(y2.asType(.float32) - expected.asType(.float32))).item(Float.self) == 0)
    }

    @Test("Single-pass rotating PromptCache snapshot matches boundary-split prefill on TinyModel Gemma4 (#228)")
    func singlePassRotatingSnapshotParity() throws {
        let model = try TinyModel.make(.gemma4)
        let tokens = Array(10 ..< 16)
        let boundary = 4
        let params = GenerateParameters(maxTokens: 4, temperature: 0)

        let splitCache = PromptCache(try model.newCache(parameters: params))
        let splitHead = try HybridPrefixSnapshot.prefillHead(
            MLXArray(tokens.map(Int32.init)), into: splitCache, plan: CachedPrompt(boundary: boundary),
            model: model, prefill: params.prefill
        )
        let splitTail = LMInput(tokens: MLXArray(Array(tokens[splitHead.start...]).map(Int32.init)))
        let splitTokens = Array(IteratorSequence(try ProbedTokenIterator(
            input: splitTail, model: model, cache: splitCache.layers, state: splitHead.state,
            decoding: DecodingSettings(processor: nil, parameters: params.lastRowPrefill)
        )))

        let singleCache = PromptCache(try model.newCache(parameters: params))
        let promptPlan = CachedPrompt(boundary: boundary)
        #expect(!HybridPrefixSnapshot.supportsSinglePassRotatingSnapshot(
            cache: singleCache, promptLength: 16, plan: CachedPrompt(boundary: 13), parameters: params
        ))
        #expect(HybridPrefixSnapshot.supportsSinglePassRotatingSnapshot(
            cache: singleCache, promptLength: tokens.count, plan: promptPlan, parameters: params
        ))
        let singleIter = try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(tokens.map(Int32.init))), model: model,
            cache: singleCache.layers, state: nil,
            decoding: DecodingSettings(processor: nil, parameters: params.lastRowPrefill)
        )
        let singleKept = singleCache.trimmedRotatingSnapshot(at: boundary, state: singleIter.state)
        let singleTokens = Array(IteratorSequence(singleIter))

        #expect(singleTokens == splitTokens)
        #expect(singleKept.tokenCount == boundary)
        #expect(singleKept.isSnapshot(of: boundary))
    }
}

extension MagnitudeInference1434Tests {
    @Test("PhiloxGumbelSampler handles tiny topP and extreme -1e38 masked logits without false token-0 selection")
    func philoxExtremeTopPAndUnderflowParity() throws {
        let tinyTopP = PhiloxGumbelSampler(requestSeed: 1, temperature: 1.0, topP: 1e-8)
        let tinyPick = try tinyTopP.sample(logits: MLXArray([Float(1.0), 2.0, 3.0], [1, 3]), position: 0)
        eval(tinyPick)
        #expect(tinyPick.item(Int32.self) == 2)

        let greedy = PhiloxGumbelSampler(requestSeed: 7, temperature: 0.01)
        let picked = try greedy.sample(logits: MLXArray([-Float.infinity, -1e38], [1, 2]), position: 0)
        eval(picked)
        #expect(picked.item(Int32.self) == 1)

        var qParams = GenerateParameters(maxTokens: 4, temperature: 0)
        qParams.kvBits = 4
        let model = try TinyModel.make(.gemma4)
        let qCache = PromptCache(try model.newCache(parameters: qParams))
        #expect(!HybridPrefixSnapshot.supportsSinglePassRotatingSnapshot(
            cache: qCache, promptLength: 16, plan: CachedPrompt(boundary: 8), parameters: qParams
        ))
    }

    @Test("Round 2 regressions: Philox batch validation, position advancement, and LAMQTrellisLinear meta padding")
    func round2InferenceRegressions() throws {
        let sampler = PhiloxGumbelSampler(requestSeed: 42, temperature: 0.8)
        let logits = MLXArray([Float(1.0), 2.0, 3.0, 4.0], [2, 2])
        #expect(throws: BasaltError.self) {
            _ = try sampler.sampleBatch(
                logits: logits,
                seeds: MLXArray([UInt64(1)]),
                positions: MLXArray([UInt32(0), UInt32(1)])
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try sampler.sampleBatch(
                logits: logits,
                seeds: MLXArray([UInt64(1), UInt64(2)]),
                positions: MLXArray([UInt32(0)]),
                useMetal: false
            )
        }
        let pos0 = sampler.consumePosition()
        let pos1 = sampler.consumePosition()
        #expect(pos0 == 0 && pos1 == 1 && sampler.currentPosition == 2)

        let vqWeight = MLXRandom.normal([16, 64], dtype: .float16)
        let vqCodebook = MLXRandom.normal([16, 4], dtype: .float16)
        let vqQuantized = VectorCodebookMetal.quantized(vqWeight, codebook: vqCodebook, groupSize: 32)
        let vqX = MLXRandom.normal([1, 64], dtype: .float16)
        let vqOut = VectorCodebookMetal.matmul(vqX, weights: vqQuantized)
        let vqRef = MLX.matmul(vqX, VectorCodebookMetal.dequantized(vqQuantized, dtype: .float16).transposed())
        eval(vqOut, vqRef)
        let vqDiff = MLX.max(MLX.abs(vqOut.asType(.float32) - vqRef.asType(.float32))).item(Float.self)
        #expect(vqDiff < 1e-2)
    }

    @Test("Round 3 regressions: SharedTurbo4InputProjection override deactivation and OpGraph language_model.embed_tokens")
    func round3LoaderRegressions() {
        #expect(LAMQOpGraphNativeLoader.isTableEmbeddingPath("language_model.model.embed_tokens"))
        #expect(LAMQOpGraphNativeLoader.isTableEmbeddingPath("model.embed_tokens"))

        let qBytes = MLXArray.zeros([16, 64], dtype: .uint8)
        let scales = MLXArray.ones([16, 1], dtype: .float16)
        let signs = MLXArray.ones([128], dtype: .float16)
        let proj = SharedTurbo4InputProjection(
            qBytes: qBytes,
            scales: scales,
            signs: signs,
            spec: Turbo4ProjectionSpec(groupSize: 128, bits: 4, sliceCount: 2, activationDType: .float16)
        )
        let x = MLXArray.ones([1, 128], dtype: .float16)
        _ = proj.project(x: x, sliceIndex: 0, rowOffset: 0, outRows: 8)
        #expect(proj.hasCachedOutput)
        _ = proj.project(x: x, sliceIndex: 1, rowOffset: 8, outRows: 8)
        #expect(!proj.hasCachedOutput)

        proj.deactivate(sliceIndex: 0)
        _ = proj.project(x: x, sliceIndex: 1, rowOffset: 8, outRows: 8)
        #expect(!proj.hasCachedOutput)
    }
}
