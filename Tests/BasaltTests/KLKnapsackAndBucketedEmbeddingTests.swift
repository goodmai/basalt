import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("LookAtMyQuant KL multiple-choice knapsack compiler and Softmax-Fisher bucketed embeddings", .serialized)
struct KLKnapsackAndBucketedEmbeddingTests {

    @Test("Spot-layer KL measurements predict missing tr2, tr4, lm5, lm6, and lm8 ratios accurately per role")
    func spotLayerRatioPrediction() throws {
        var records: [KLKnapsackCandidate] = []
        let roles = [("q_proj", 0.004), ("v_proj", 0.020)]
        let spotRatios: [KLKnapsackCodeOption: Double] = [
            .tr2: 4.10, .tr3: 1.0, .tr4: 0.25, .lm4: 0.45, .lm5: 0.12, .lm6: 0.03, .lm8: 0.002, .fp16: 0.0
        ]
        for layer in 0 ..< 4 {
            for (role, baseKL) in roles {
                let item = KLKnapsackItemSpec(
                    itemID: "\(layer).\(role)", kind: .linear, role: role, rows: 128, cols: 128, layerIndex: layer)
                let scale = 1.0 + 0.1 * Double(layer)
                if layer == 0 || layer == 3 {
                    for (opt, ratio) in spotRatios {
                        records.append(KLKnapsackCandidate(item: item, option: opt, klDivergence: baseKL * scale * ratio))
                    }
                } else {
                    records.append(KLKnapsackCandidate(item: item, option: .tr3, klDivergence: baseKL * scale))
                }
            }
        }
        let predicted = try KLKnapsackCompiler.predictMissingOptions(from: records)
        #expect(abs((predicted.ratios.overall[.tr2] ?? 0) - 4.10) < 1e-6)
        #expect(abs((predicted.ratios.overall[.tr4] ?? 0) - 0.25) < 1e-6)
        #expect(abs((predicted.ratios.overall[.lm5] ?? 0) - 0.12) < 1e-6)
        #expect(abs((predicted.ratios.overall[.lm6] ?? 0) - 0.03) < 1e-6)
        #expect(abs((predicted.ratios.overall[.lm8] ?? 0) - 0.002) < 1e-6)
        let layer1VProj = predicted.candidates.filter { $0.item.itemID == "1.v_proj" }
        let l1Tr2 = try #require(layer1VProj.first { $0.option == .tr2 })
        let l1Lm5 = try #require(layer1VProj.first { $0.option == .lm5 })
        #expect(l1Tr2.isPredicted)
        #expect(abs(l1Tr2.klDivergence - 0.020 * 1.1 * 4.10) < 1e-9)
        #expect(abs(l1Lm5.klDivergence - 0.020 * 1.1 * 0.12) < 1e-9)
        let unmeasuredRole = KLKnapsackItemSpec(itemID: "0.gate_proj", kind: .linear, role: "gate_proj", rows: 64, cols: 64, layerIndex: 0)
        let fallbackPred = try KLKnapsackCompiler.predictMissingOptions(
            from: [KLKnapsackCandidate(item: unmeasuredRole, option: .tr3, klDivergence: 0.01)],
            targetOptions: [.tr2, .tr3, .tr4, .lm5, .lm6, .lm8])
        let gateTr4 = try #require(fallbackPred.candidates.first { $0.option == .tr4 })
        #expect(abs(gateTr4.klDivergence - 0.01 * (KLKnapsackCodeOption.defaultRatiosToTr3[.tr4] ?? 0)) < 1e-9)
    }

    @Test("Floor subtraction removes baseline noise per layer without producing negative KL")
    func floorSubtraction() throws {
        let item = KLKnapsackItemSpec(itemID: "0.q_proj", kind: .linear, role: "q_proj", rows: 64, cols: 64, layerIndex: 0)
        let res = try KLKnapsackCompiler.predictMissingOptions(
            from: [
                KLKnapsackCandidate(item: item, option: .tr3, klDivergence: 0.010),
                KLKnapsackCandidate(item: item, option: .lm8, klDivergence: 0.002),
            ],
            targetOptions: [.tr3, .lm8],
            floorOption: .lm8)
        let tr3 = try #require(res.candidates.first { $0.option == .tr3 })
        let lm8 = try #require(res.candidates.first { $0.option == .lm8 })
        #expect(abs(tr3.klDivergence - 0.008) < 1e-9)
        #expect(abs(lm8.klDivergence) < 1e-9)
    }

    @Test("DP multiple-choice knapsack beats uniform allocation at equal byte budget and respects disk, laptop, server, and npu cost models")
    func dpKnapsackCostModelsAndMonotonicImprovement() throws {
        let candidates = Self.syntheticMixedModelCandidates()
        let diskPlan = try KLKnapsackCompiler.allocate(
            candidates: candidates,
            costModel: .preset(.disk),
            budget: .matchReference(reference: [.linear: .tr3, .embed: .tr3], scale: 1.0),
            includedKinds: [.linear, .embed])
        let uniformKL = candidates
            .filter { $0.item.kind != .kv && $0.option == .tr3 }
            .reduce(0.0) { $0 + $1.klDivergence }
        #expect(diskPlan.totalCost <= diskPlan.budget + 1e-3)
        #expect(diskPlan.totalPredictedKL < uniformKL)
        let vProjSel = try #require(diskPlan.selections.first { $0.itemID == "0.v_proj" })
        let qProjSel = try #require(diskPlan.selections.first { $0.itemID == "0.q_proj" })
        #expect(vProjSel.option.bitsPerWeight >= qProjSel.option.bitsPerWeight)

        let laptopPlan = try KLKnapsackCompiler.allocate(
            candidates: candidates,
            costModel: .preset(.laptop),
            budget: .matchReference(reference: [.linear: .tr3, .embed: .fp16, .kv: .kv4], scale: 1.0))
        let serverPlan = try KLKnapsackCompiler.allocate(
            candidates: candidates,
            costModel: .preset(.server),
            budget: .matchReference(reference: [.linear: .tr3, .embed: .fp16, .kv: .kv4], scale: 1.0))
        #expect(laptopPlan.totalCost <= laptopPlan.budget + 1e-3)
        #expect(serverPlan.totalCost <= serverPlan.budget + 1e-3)
        let serverLinearsBPW = serverPlan.summaryByKind[KLKnapsackItemKind.linear.rawValue] ?? 0
        let laptopLinearsBPW = laptopPlan.summaryByKind[KLKnapsackItemKind.linear.rawValue] ?? 0
        #expect(serverLinearsBPW >= laptopLinearsBPW)

        let npuCand = Self.opSensitiveCandidates()
        let laptopOps = try KLKnapsackCompiler.allocate(
            candidates: npuCand, costModel: .preset(.laptop), budget: .bitsPerWeight(3.6), allowedOptions: [.tr3, .lm4])
        let npuOps = try KLKnapsackCompiler.allocate(
            candidates: npuCand, costModel: .preset(.npu),
            budget: .matchReference(reference: [.linear: .lm4], scale: 1.0), allowedOptions: [.tr3, .lm4])
        #expect(laptopOps.selections.allSatisfy { $0.option == .tr3 })
        #expect(npuOps.selections.allSatisfy { $0.option == .lm4 })

        #expect(throws: BasaltError.self) {
            _ = try KLKnapsackCompiler.allocate(
                candidates: candidates, costModel: .preset(.disk), budget: .absolute(1.0), includedKinds: [.linear])
        }
    }

    @Test("Bucket sizes double geometrically and sfisher-mix blends 50/50 Softmax-Fisher with corpus frequency")
    func sfisherMixBucketPartitioning() throws {
        let largeSizes = try BucketedEmbeddingPlanner.bucketSizes(vocabSize: 49_152, firstBucketSize: 256)
        #expect(largeSizes == [256, 256, 512, 1024, 2048, 4096, 8192, 16_384, 16_384])
        #expect(largeSizes.reduce(0, +) == 49_152)

        let tinySizes = try BucketedEmbeddingPlanner.bucketSizes(vocabSize: 256, firstBucketSize: 16)
        #expect(tinySizes == [16, 16, 32, 64, 128])

        let freqs = [100.0, 50.0, 10.0, 1.0]
        let fisher = [1.0, 1.0, 200.0, 1.0]
        let mixScores = try BucketedEmbeddingPlanner.tokenImportanceScores(
            corpusFrequencies: freqs, softmaxFisher: fisher, mode: .softmaxFisherMix)
        let sumF = freqs.reduce(0, +)
        let sumSF = fisher.reduce(0, +)
        let expectedTok2 = 0.5 * (200.0 / sumSF) + 0.5 * (10.0 / sumF)
        #expect(abs(mixScores[2] - expectedTok2) < 1e-12)
        let (order, _) = try BucketedEmbeddingPlanner.rankedTokenOrder(
            corpusFrequencies: freqs, softmaxFisher: fisher, mode: .softmaxFisherMix, specialTokenIDs: [3])
        #expect(order[0] == 3)
        #expect(order[1] == 2)
    }

    @Test("BucketedEmbeddingLinear performs O(d) lookup and output projection across FP16, 8, 6, 5, 4, 3, and 2-bit buckets with RHT parity")
    func bucketedEmbeddingAllWidthsAndRHTParity() throws {
        let vocab = 256
        let hidden = 64
        let freqs = (0 ..< vocab).map { Double(vocab - $0) }
        let fisher = (0 ..< vocab).map { Double((($0 * 7) % vocab) + 1) }
        let config = BucketedEmbeddingPlanConfig(groupSize: 64, orderMode: .softmaxFisherMix, firstBucketSize: 16, useHiddenRHT: true)
        let widths: [BucketedEmbeddingWidth] = [.fp16, .bits8, .bits6, .bits5, .bits4, .bits3]
        let plan = try BucketedEmbeddingPlanner.makePlan(
            vocabSize: vocab, hiddenSize: hidden, corpusFrequencies: freqs, softmaxFisher: fisher,
            config: config, bucketWidths: widths)
        #expect(plan.buckets.count == 5)
        #expect(plan.buckets.map(\.width) == [.fp16, .bits8, .bits6, .bits5, .bits4])

        let tailPlan = try BucketedEmbeddingPlanner.makePlan(
            vocabSize: vocab, hiddenSize: hidden, corpusFrequencies: freqs, softmaxFisher: fisher,
            config: BucketedEmbeddingPlanConfig(groupSize: 64, orderMode: .softmaxFisherMix, firstBucketSize: 4, useHiddenRHT: true),
            bucketWidths: BucketedEmbeddingPlanner.defaultTieredWidths)
        #expect(tailPlan.buckets.count == 7)
        #expect(tailPlan.buckets.last?.width == .bits2)
        #expect(tailPlan.buckets.map(\.width) == BucketedEmbeddingPlanner.defaultTieredWidths)

        let denseWeight = MLXRandom.normal([vocab, hidden], dtype: .float32, loc: 0, scale: 0.25, key: MLXRandom.key(42))
        eval(denseWeight)
        let bucketed = try BucketedEmbeddingLinear(weight: denseWeight, plan: tailPlan)
        #expect(bucketed.estimatedStoredBytes() < tailPlan.denseFP16Bytes)

        let reconstructed = bucketed.dequantizedFullWeight(dtype: .float32)
        let singleToken = MLXArray([Int32(plan.buckets[0].tokenIDs[0])])
        let singleRow = bucketed(singleToken)
        let singleExpected = reconstructed.take(singleToken, axis: 0)
        eval(singleRow, singleExpected)
        let lookupErr = abs(singleRow - singleExpected).max().item(Float.self)
        #expect(lookupErr < 1e-4)

        let probeTokens = MLXArray(tailPlan.buckets.map { $0.tokenIDs[0] }).reshaped(1, tailPlan.buckets.count)
        let batchRows = bucketed(probeTokens)
        let batchExpected = reconstructed.take(probeTokens.flattened(), axis: 0).reshaped(1, tailPlan.buckets.count, hidden)
        eval(batchRows, batchExpected)
        #expect(abs(batchRows - batchExpected).max().item(Float.self) < 1e-4)

        let hiddenStates = MLXRandom.normal([2, 3, hidden], dtype: .float32, loc: 0, scale: 0.5, key: MLXRandom.key(7))
        let logitsGot = bucketed.asLinear(hiddenStates)
        let logitsRef = matmul(hiddenStates, reconstructed.T)
        eval(logitsGot, logitsRef)
        let projErr = abs(logitsGot - logitsRef).max().item(Float.self)
        #expect(projErr < 5e-3)
    }

    @Test("TinyModel untied Qwen3 achieves #228 parity and monotonic KL improvement over uniform quantization at equal byte budget")
    func tinyModelUntiedQwen3EqualByteMonotonicKL() throws {
        let qwen = try TinyModel.make(.qwen3)
        let sequences: [[Int32]] = [
            [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 9, 10, 1, 2],
            [1, 2, 5, 11, 12, 1, 2, 3, 13, 14, 15, 1, 2, 3, 4, 5],
        ]
        let evalInput = MLXArray([Int32]([1, 2, 3, 4, 5, 6, 7, 8])).reshaped(1, 8)
        let refLogits = qwen(evalInput, cache: nil)
        eval(refLogits)

        let stats = try BucketedEmbeddingCalibrator.collectStats(model: qwen, sequences: sequences, vocabSize: 256)
        let cfg = BucketedEmbeddingPlanConfig(groupSize: 64, orderMode: .softmaxFisherMix, firstBucketSize: 16, useHiddenRHT: true)
        let uniform3Plan = try BucketedEmbeddingPlanner.makePlan(
            vocabSize: 256, hiddenSize: 64, corpusFrequencies: stats.corpusFrequencies, softmaxFisher: stats.softmaxFisher,
            config: cfg, bucketWidths: [.bits3])
        let (knapsackPlan, _) = try BucketedEmbeddingPlanner.makePlanWithKnapsack(
            vocabSize: 256, hiddenSize: 64, stats: stats, config: cfg.withTargets(kind: .head),
            costModel: .preset(.disk),
            budget: .absolute(Double(uniform3Plan.totalEstimatedBytes) * 8.0))
        #expect(knapsackPlan.totalEstimatedBytes <= uniform3Plan.totalEstimatedBytes)
        #expect(knapsackPlan.buckets.first?.width.rawValue ?? 0 > 3)

        let qwenUniform = try TinyModel.make(.qwen3)
        try BucketedEmbeddingInstaller.install(into: qwenUniform, embedPlan: uniform3Plan, headPlan: uniform3Plan)
        let uniformLogits = qwenUniform(evalInput, cache: nil)
        eval(uniformLogits)

        let qwenMixed = try TinyModel.make(.qwen3)
        try BucketedEmbeddingInstaller.install(into: qwenMixed, embedPlan: knapsackPlan, headPlan: knapsackPlan)
        let mixedLogits = qwenMixed(evalInput, cache: nil)
        eval(mixedLogits)

        let uniformKL = Self.meanTokenKL(referenceLogits: refLogits, candidateLogits: uniformLogits)
        let mixedKL = Self.meanTokenKL(referenceLogits: refLogits, candidateLogits: mixedLogits)
        #expect(mixedKL.isFinite && uniformKL.isFinite)
        #expect(mixedKL < uniformKL)
    }
}

extension KLKnapsackAndBucketedEmbeddingTests {
    @Test("TinyModel tied LFM2 exercises both lookup and asLinear with #228 greedy parity and monotonic KL improvement")
    func tinyModelTiedLFM2ParityAndMonotonicKL() throws {
        let lfm = try TinyModel.make(.lfm2)
        let sequences: [[Int32]] = [
            [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 9, 10, 1, 2],
            [1, 2, 5, 11, 12, 1, 2, 3, 13, 14, 15, 1, 2, 3, 4, 5],
        ]
        let evalInput = MLXArray([Int32]([1, 2, 3, 4, 5, 6, 7, 8])).reshaped(1, 8)
        let refLogits = lfm(evalInput, cache: nil)
        eval(refLogits)

        let stats = try BucketedEmbeddingCalibrator.collectStats(model: lfm, sequences: sequences, vocabSize: 256)
        let cfg = BucketedEmbeddingPlanConfig(groupSize: 64, orderMode: .softmaxFisherMix, firstBucketSize: 16, useHiddenRHT: true)
        let highPlan = try BucketedEmbeddingPlanner.makePlan(
            vocabSize: 256, hiddenSize: 64, corpusFrequencies: stats.corpusFrequencies, softmaxFisher: stats.softmaxFisher,
            config: cfg, bucketWidths: [.fp16, .bits8, .bits8, .bits8, .bits8])
        try BucketedEmbeddingInstaller.install(into: lfm, embedPlan: highPlan, headPlan: nil)
        let highLogits = lfm(evalInput, cache: nil)
        eval(highLogits)
        let highKL = Self.meanTokenKL(referenceLogits: refLogits, candidateLogits: highLogits)
        #expect(highKL.isFinite && highKL < 1e-3)
        let refTop = argMax(refLogits[0, 7], axis: -1).item(Int32.self)
        let gotTop = argMax(highLogits[0, 7], axis: -1).item(Int32.self)
        #expect(refTop == gotTop)

        let lfmUniform = try TinyModel.make(.lfm2)
        let uniform3Plan = try BucketedEmbeddingPlanner.makePlan(
            vocabSize: 256, hiddenSize: 64, corpusFrequencies: stats.corpusFrequencies, softmaxFisher: stats.softmaxFisher,
            config: cfg, bucketWidths: [.bits3])
        try BucketedEmbeddingInstaller.install(into: lfmUniform, embedPlan: uniform3Plan, headPlan: nil)
        let uniformLogits = lfmUniform(evalInput, cache: nil)
        eval(uniformLogits)

        let lfmMixed = try TinyModel.make(.lfm2)
        let (mixedPlan, _) = try BucketedEmbeddingPlanner.makePlanWithKnapsack(
            vocabSize: 256, hiddenSize: 64, stats: stats, config: cfg,
            costModel: .preset(.disk),
            budget: .absolute(Double(uniform3Plan.totalEstimatedBytes) * 8.0))
        try BucketedEmbeddingInstaller.install(into: lfmMixed, embedPlan: mixedPlan, headPlan: nil)
        let mixedLogits = lfmMixed(evalInput, cache: nil)
        eval(mixedLogits)
        let uniformKL = Self.meanTokenKL(referenceLogits: refLogits, candidateLogits: uniformLogits)
        let mixedKL = Self.meanTokenKL(referenceLogits: refLogits, candidateLogits: mixedLogits)
        #expect(mixedKL.isFinite && uniformKL.isFinite)
        #expect(mixedKL < uniformKL)
    }

    private static func meanTokenKL(referenceLogits: MLXArray, candidateLogits: MLXArray) -> Float {
        let refLP = logSoftmax(referenceLogits.asType(.float32), axis: -1)
        let candLP = logSoftmax(candidateLogits.asType(.float32), axis: -1)
        let kl = (exp(refLP) * (refLP - candLP)).sum(axis: -1).mean()
        eval(kl)
        return kl.item(Float.self)
    }

    private static func syntheticMixedModelCandidates() -> [KLKnapsackCandidate] {
        var out: [KLKnapsackCandidate] = []
        let opts: [KLKnapsackCodeOption] = [.tr2, .tr3, .tr4, .lm5, .lm6, .lm8, .fp16]
        let items: [(String, KLKnapsackItemKind, String, Int, Double)] = [
            ("0.v_proj", .linear, "v_proj", 0, 0.040),
            ("0.q_proj", .linear, "q_proj", 0, 0.005),
            ("1.down_proj", .linear, "down_proj", 1, 0.015),
            ("embed.0", .embed, "embed", 0, 0.030),
            ("embed.1", .embed, "embed", 0, 0.002),
        ]
        for (id, kind, role, layer, baseKL) in items {
            let spec = KLKnapsackItemSpec(itemID: id, kind: kind, role: role, rows: 128, cols: 128, layerIndex: layer)
            for opt in opts {
                let ratio = KLKnapsackCodeOption.defaultRatiosToTr3[opt] ?? 0.0
                out.append(KLKnapsackCandidate(item: spec, option: opt, klDivergence: baseKL * ratio))
            }
        }
        let kvSpec = KLKnapsackItemSpec(itemID: "kv.0.k", kind: .kv, role: "kv", rows: 0, cols: 0, layerIndex: 0)
        for (opt, kl, bpt) in [(KLKnapsackCodeOption.kv2, 0.05, 2.0), (.kv4, 0.01, 4.0), (.kv8, 0.0005, 8.0)] {
            out.append(KLKnapsackCandidate(item: kvSpec, option: opt, klDivergence: kl, bits: 0, kvBitsPerToken: bpt))
        }
        return out
    }

    private static func opSensitiveCandidates() -> [KLKnapsackCandidate] {
        let spec = KLKnapsackItemSpec(itemID: "0.up_proj", kind: .linear, role: "up_proj", rows: 128, cols: 128, layerIndex: 0)
        return [
            KLKnapsackCandidate(item: spec, option: .tr3, klDivergence: 0.005),
            KLKnapsackCandidate(item: spec, option: .lm4, klDivergence: 0.006),
        ]
    }
}
