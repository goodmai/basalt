import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Accuracy-first thinking-trace calibration, 3-stage exact-byte DP allocator, and mid-PV equal-byte reallocation (#1383)", .serialized)
struct AccuracyFirstQuantAndReallocTests {
    @Test("Focused-contest calibration gives higher weight to late narrow two-way decisions than diffuse distributions")
    func focusedForksGainWeightWithAccumulatedContext() throws {
        let scores = MLXArray([Float(0.0), 0.0, -20.0, -20.0, 0.0, 0.0, 0.0, 0.0], [2, 1, 1, 4])
        let logits = broadcast(scores, to: [2, 2, 8, 4])
        let pos = MLXArray(Array(0 ..< 8).map(Int32.init), [1, 8])
        let starts = MLXArray([Int32(6), 0], [2, 1])
        let mask = (pos .>= starts).expandedDimensions(axis: 0)
        let masks = AccuracyFirstTokenMasks(attentionMask: mask, isResponse: MLXArray(Float(0)))
        let features = try AccuracyFirstCalibration.extractTokenFeatures(logits: logits, masks: masks)
        let weights = AccuracyFirstCalibration.focusedContestTokenWeights(features, digitOrCodeBoost: 1.0)
        eval(features.entropy, features.margin12, weights)

        #expect(features.entropy[0, 1, -1].item(Float.self) < features.entropy[1, 1, -1].item(Float.self))
        #expect(abs(features.margin12).max().item(Float.self) == 0)
        let wMean = weights.mean().item(Float.self)
        #expect(abs(wMean - 1.0) < 1e-5)
        #expect(weights[0, 1, -1].item(Float.self) > weights[1, 1, -1].item(Float.self))
        #expect(weights[0, 1, -1].item(Float.self) > weights[0, 0, -1].item(Float.self))
        #expect(weights[0, 0, -1].item(Float.self) > weights[0, 0, -2].item(Float.self))
    }

    @Test("Chunked sequence feature extraction matches full-sequence softmax/topk across masks and applies 10x digit/code weighting")
    func chunkedFeaturesAndTenXDigitOrCodeWeighting() throws {
        let rng = MLXRandom.RandomState(seed: 1383)
        let logits = MLXRandom.normal([2, 259, 23], key: rng).asType(.float32)
        let idx = MLXArray(Array(0 ..< 259).map(Int32.init), [1, 259])
        let starts = MLXArray([Int32(0), 3], [2, 1])
        let mask = (idx .>= starts) .&& (idx .< Int32(255))
        let masks = AccuracyFirstTokenMasks(
            attentionMask: mask, isThink: idx .< Int32(128), isPostThink: idx .> Int32(128),
            isSpecialBoundary: idx .== Int32(128), isDigitOrCode: (idx % Int32(7)) .== Int32(0))
        let chunked = try AccuracyFirstCalibration.extractTokenFeatures(logits: logits, masks: masks, chunkSize: 64)
        let full = try AccuracyFirstCalibration.extractTokenFeatures(logits: logits, masks: masks, chunkSize: 512)
        let entDiff = abs(chunked.entropy - full.entropy).max()
        let top1Diff = abs(chunked.top1Prob - full.top1Prob).max()
        let marginDiff = abs(chunked.margin12 - full.margin12).max()
        eval(chunked.allArrays + full.allArrays + [entDiff, top1Diff, marginDiff])
        #expect(entDiff.item(Float.self) < 1e-5)
        #expect(top1Diff.item(Float.self) < 1e-5)
        #expect(marginDiff.item(Float.self) < 1e-5)
        #expect(chunked.posFrac[1, 3].item(Float.self) == 0)
        #expect(abs(chunked.posFrac[1, 254].item(Float.self) - 1.0) < 1e-5)
        #expect(abs(chunked.seqLenNorm[1, 128].item(Float.self) - Float(252.0 / 259.0)) < 1e-5)

        let uniform = MLXArray.zeros([1, 2, 8], dtype: .float32)
        let dcMask = AccuracyFirstTokenMasks(isDigitOrCode: MLXArray([Float(0.0), 1.0], [1, 2]))
        let dcWeights = try AccuracyFirstCalibration.calibrationWeights(logits: uniform, masks: dcMask)
        eval(dcWeights)
        #expect(abs(dcWeights.mean().item(Float.self) - 1.0) < 1e-5)
        #expect(dcWeights[0, 1].item(Float.self) / dcWeights[0, 0].item(Float.self) >= 10.0)
    }

    @Test("Token mask classifier marks thinking spans, post-thinking spans, special boundaries, and numeric or code tokens")
    func tokenPieceClassifierDetectsThinkAndCodeTokens() {
        let pieces = [["<think>", "step", "42", "</think>", "result", "{x}", "<|endoftext|>"]]
        let masks = AccuracyFirstCalibration.tokenMasks(tokenPieces: pieces)
        let think = masks.isThink!.asArray(Float.self)
        let post = masks.isPostThink!.asArray(Float.self)
        let boundary = masks.isSpecialBoundary!.asArray(Float.self)
        let digitCode = masks.isDigitOrCode!.asArray(Float.self)
        #expect(boundary == [1, 0, 0, 1, 0, 0, 1])
        #expect(think == [0, 1, 1, 0, 0, 0, 0])
        #expect(post == [0, 0, 0, 0, 1, 1, 0])
        #expect(digitCode == [0, 0, 1, 0, 0, 1, 0])
    }

    @Test("Empty and singleton teacher logit dimensions return zeroed float32 features and normalized weights")
    func emptyAndSingletonDimensions() throws {
        for shape in [[0, 8], [2, 0, 8], [0, 4, 8], [2, 3, 0], [2, 3, 1], [4]] {
            let logits = MLXArray.zeros(shape, dtype: .float16)
            let features = try AccuracyFirstCalibration.extractTokenFeatures(logits: logits)
            let weights = AccuracyFirstCalibration.focusedContestTokenWeights(features)
            eval(features.allArrays + [weights])
            let expectedShape = Array(shape.dropLast())
            #expect(weights.shape == expectedShape)
            #expect(weights.dtype == .float32)
            if weights.size > 0 {
                #expect(isFinite(weights).all().item(Bool.self))
                #expect((weights .> Float(0)).all().item(Bool.self))
                #expect(abs(weights.mean().item(Float.self) - 1.0) < 1e-5)
            }
        }
    }

    @Test("Non-finite teacher logits produce finite bounded features, probabilities, and calibration weights")
    func nonFiniteLogitsAndFeatures() throws {
        let rows: [Float] = [
            Float.nan, 1.0, -Float.infinity,
            Float.infinity, Float.infinity, 2.0,
            -Float.infinity, -Float.infinity, -Float.infinity,
            Float.nan, Float.nan, Float.nan,
        ]
        let edgeLogits = MLXArray(rows, [4, 3])
        let edgeFeatures = try AccuracyFirstCalibration.extractTokenFeatures(
            logits: edgeLogits, masks: AccuracyFirstTokenMasks(attentionMask: MLXArray(false)))
        let edgeWeights = AccuracyFirstCalibration.focusedContestTokenWeights(edgeFeatures)
        eval(edgeFeatures.allArrays + [edgeWeights])
        for arr in edgeFeatures.allArrays {
            #expect(isFinite(arr).all().item(Bool.self))
        }
        #expect(isFinite(edgeWeights).all().item(Bool.self))
        #expect(edgeWeights.min().item(Float.self) > 0.0)
        #expect(Self.approx(edgeFeatures.top1Prob[0].item(Float.self), 1.0))
        #expect(Self.approx(edgeFeatures.top1Prob[1].item(Float.self), 0.5))
        #expect(Self.approx(edgeFeatures.top1Prob[2].item(Float.self), Float(1.0 / 3.0)))
        #expect(Self.approx(edgeFeatures.margin12[0].item(Float.self), 40.0))
        #expect(edgeFeatures.margin12[1].item(Float.self) == 0.0)
    }

    private static func approx(_ a: Float, _ b: Float, tol: Float = 1e-5) -> Bool {
        tol > abs(a - b)
    }
}

extension AccuracyFirstQuantAndReallocTests {
    @Test("Packed-byte layout prices weights, scales, biases, headers, and alignment padding accurately across all fractional rates")
    func packedBytePricingAcrossRates() {
        var layout = AccuracyFirstPackingLayout(
            scaleBytesPerRow: 2, groupSize: 64, hasBiases: true,
            headerBytesPerMatrix: 64, rowAlignmentBytes: 4, tensorAlignmentBytes: 16)
        layout.includeInputSigns = true
        layout.embeddedTableBytes = 4096 * 4
        let costs = layout.packedByteCosts(rows: 128, cols: 256)
        #expect(costs.count == AccuracyFirstFormat.allCases.count)
        let ordered = AccuracyFirstFormat.allCases.sorted {
            ($0.nominalRate, $0.rawValue) < ($1.nominalRate, $1.rawValue)
        }
        var prevTrellis = 0
        for fmt in ordered where fmt.isTrellis {
            let b = costs[fmt.rawValue] ?? 0
            #expect(b > prevTrellis)
            prevTrellis = b
        }
        #expect((costs["rtr4"] ?? 0) > (costs["lm4"] ?? 0))
        #expect((costs["fp16"] ?? 0) > (costs["lm8"] ?? 0))
        #expect(layout.packedBytes(rows: 0, cols: 256, format: .rtr2) == 0)
    }

    @Test("Sensitivity, empirical residual curves, and 3-stage DP allocator preserve exact byte budgets and beat greedy on non-convex menus")
    func sensitivityCurvesAndThreeStageDPAllocator() throws {
        let specA = Self.makeSpec("m", kl2: 1.0, depth: 0.5, role: .attnK, kind: .fullAttn)
        let baseSpec = Self.makeSpec("base", kl2: 1.0, depth: 0.0)
        let baseSens = AccuracyFirstAllocatorCore.sensitivity(of: baseSpec)
        #expect(abs(baseSens - (0.4 + 4096e-10)) < 1e-12)
        let expected = baseSens * 1.35 * 1.5 * (1.0 + 0.18 * pow(0.5, 4))
        #expect(abs(AccuracyFirstAllocatorCore.sensitivity(of: specA) - expected) < 1e-12)

        let smoothSpec = Self.makeSpec("smooth", kl2: 1.0).withProbeCurves([
            "rtr1": AccuracyFirstProbeMetrics(kl: 2.0), "rtr2": AccuracyFirstProbeMetrics(kl: 1.0),
            "rtr3": AccuracyFirstProbeMetrics(kl: 0.5), "rtr4": AccuracyFirstProbeMetrics(kl: 0.25),
        ])
        let smooth = AccuracyFirstAllocatorCore.empiricalResidualCurve(
            spec: smoothSpec, rates: AccuracyFirstAllocatorCore.defaultFormatRates, logRatio: Foundation.log(0.5))
        #expect(abs(smooth.confidence - 1.0) < 1e-9)
        #expect(smooth.xs == [1.0, 2.0, 3.0, 4.0])

        let specs = (0 ..< 25).map { Self.makeSpec("m\($0)", kl2: Double($0 + 1), depth: Double($0) / 24.0) }
        var costs: [String: [String: Int]] = [:]
        for (i, s) in specs.enumerated() {
            costs[s.key] = ["rtr1": 11 + i, "rtr2": 23 + 3 * i, "rtr3": 42 + 4 * i, "fp16": 61 + 7 * i]
        }
        let minB = costs.values.reduce(0) { $0 + ($1["rtr1"] ?? 0) }
        let maxB = costs.values.reduce(0) { $0 + ($1["fp16"] ?? 0) }
        #expect(throws: BasaltError.self) {
            _ = try AccuracyFirstAllocatorCore.allocate(specs: specs, budgetBytes: minB - 1, formatCosts: costs)
        }
        for budget in [minB, minB + 1, (minB + maxB) / 2, maxB - 1, maxB, maxB * 2] {
            let res = try AccuracyFirstAllocatorCore.allocate(specs: specs, budgetBytes: budget, formatCosts: costs)
            let used = res.allocations.reduce(0) { $0 + (costs[$1.key]?[$1.value] ?? 0) }
            #expect(used == res.totalBytes && used <= budget)
            if budget >= maxB { #expect(used == maxB) }
        }

        let donors = [Self.makeSpec("d0", kl2: 15), Self.makeSpec("d1", kl2: 15), Self.makeSpec("buyer", kl2: 35)]
        let nonConvexCosts: [String: [String: Int]] = [
            "d0": ["rtr2": 10, "fp16": 14],
            "d1": ["rtr2": 10, "fp16": 14],
            "buyer": ["rtr2": 10, "rtr2p25": 17, "fp16": 20],
        ]
        let repaired = try AccuracyFirstAllocatorCore.allocate(specs: donors, budgetBytes: 40, formatCosts: nonConvexCosts)
        #expect(repaired.totalBytes == 40)
        #expect(repaired.allocations == ["d0": "rtr2", "d1": "rtr2", "buyer": "fp16"])

        let tied = try AccuracyFirstAllocatorCore.allocate(
            specs: [Self.makeSpec("t")], budgetBytes: 100, formatCosts: ["t": ["lm4": 100, "rtr4": 100]])
        #expect(tied.allocations["t"] == "rtr4")

        let shapeSpecs = [Self.makeSpec("a", kl2: 0.2), Self.makeSpec("b", kl2: 5.0)]
        let shapes = ["a": (rows: 64, cols: 128), "b": (rows: 64, cols: 128)]
        let layout = AccuracyFirstPackingLayout(groupSize: 64, hasBiases: true)
        let floorCosts = layout.packedByteCosts(rows: 64, cols: 128, formats: [.rtr1p5, .rtr3])
        let minShapeBudget = 2 * (floorCosts["rtr1p5"] ?? 0)
        let midShapeBudget = (floorCosts["rtr1p5"] ?? 0) + (floorCosts["rtr3"] ?? 0)
        let shapeRes = try AccuracyFirstAllocatorCore.allocate(
            specs: shapeSpecs, shapes: shapes, layout: layout,
            budgetBytes: midShapeBudget, formats: [.rtr1p5, .rtr3])
        #expect(shapeRes.totalBytes >= minShapeBudget && shapeRes.totalBytes <= midShapeBudget)
        #expect(shapeRes.allocations["b"] == "rtr3" && shapeRes.allocations["a"] == "rtr1p5")
    }
}

extension AccuracyFirstQuantAndReallocTests {
    @Test("Equal-byte reallocation shifts bits to high proximal-gap layers, conserves exact bytes, and is invariant to layer scaling")
    func equalByteReallocationValueCore() {
        let entries = [
            PVReallocationEntry(path: "model.layers.0.mlp.down_proj", layerIndex: 0, currentBits: 3, rows: 32, cols: 64, rawSensitivity: 1.0),
            PVReallocationEntry(path: "model.layers.0.mlp.up_proj", layerIndex: 0, currentBits: 3, rows: 16, cols: 128, rawSensitivity: 2.0),
            PVReallocationEntry(path: "model.layers.1.mlp.down_proj", layerIndex: 1, currentBits: 2, rows: 32, cols: 64, rawSensitivity: 1.0),
            PVReallocationEntry(path: "model.layers.1.mlp.up_proj", layerIndex: 1, currentBits: 2, rows: 16, cols: 128, rawSensitivity: 2.0),
        ]
        let gaps = [0: 0.01, 1: 0.10]
        let res = PVTuner.solveEqualByteReallocation(entries: entries, proximalKLGaps: gaps, maxDeltaBits: 1, minBits: 1, maxBits: 4)
        #expect(res.newBytes <= res.baseBytes)
        #expect(res.newBytes == res.baseBytes)
        #expect(res.changedCount > 0)
        for e in entries {
            let nk = res.bitsByPath[e.path] ?? 0
            #expect(abs(nk - e.currentBits) <= 1)
            #expect((1 ... 4).contains(nk))
        }
        let l0After = entries.filter { $0.layerIndex == 0 }.reduce(0) { $0 + (res.bitsByPath[$1.path] ?? 0) * $1.rows * $1.cols }
        let l0Before = entries.filter { $0.layerIndex == 0 }.reduce(0) { $0 + $1.currentBits * $1.rows * $1.cols }
        let l1After = entries.filter { $0.layerIndex == 1 }.reduce(0) { $0 + (res.bitsByPath[$1.path] ?? 0) * $1.rows * $1.cols }
        let l1Before = entries.filter { $0.layerIndex == 1 }.reduce(0) { $0 + $1.currentBits * $1.rows * $1.cols }
        #expect(l0After < l0Before && l1After > l1Before)

        let skewed = entries.map { e in
            var copy = e
            if copy.layerIndex == 0 { copy.rawSensitivity *= 10_000.0 }
            return copy
        }
        let skewedRes = PVTuner.solveEqualByteReallocation(entries: skewed, proximalKLGaps: gaps, maxDeltaBits: 1, minBits: 1, maxBits: 4)
        #expect(skewedRes.bitsByPath == res.bitsByPath)
    }

    @Test("Mid-PV equal-byte reallocation on TinyModel.qwen35 measures proximal KL gaps, conserves total bytes, and reduces teacher KL")
    func midPVReallocationOnTinyQwen35() throws {
        let teacher = try TinyModel.make(.qwen35)
        let student = try TinyModel.make(.qwen35)
        let root = student as Module
        let teacherParams = Dictionary(uniqueKeysWithValues: (teacher as Module).parameters().flattened())
        root.update(parameters: ModuleParameters.unflattened(Array(teacherParams)))
        quantize(model: root, groupSize: 32, bits: 3, mode: .affine) { path, _ in
            PVTuner.textBlockIndex(path) != nil
        }
        eval(root)

        var train: [PVTeacherBatch] = []
        for b in 0 ..< 4 {
            let toks = (0 ..< 20).map { Int32((b * 23 + $0 * 7 + 3) % 240) }
            train.append(Self.teacherBatch(from: teacher, tokens: toks))
        }
        let valToks = (0 ..< 20).map { Int32(($0 * 13 + 9) % 240) }
        let val = [Self.teacherBatch(from: teacher, tokens: valToks)]

        let wLoss = AccuracyFirstCalibration.weightedKLLossArrays(
            student, inputs: MLXArray(val[0].tokens)[.newAxis],
            ids: MLXArray(val[0].topIDs).reshaped(val[0].seqLen, val[0].topK),
            tLogp: MLXArray(val[0].topLogprobs).reshaped(val[0].seqLen, val[0].topK),
            weights: MLXArray.ones([val[0].seqLen], dtype: .float32))
        eval(wLoss)
        #expect(wLoss.item(Float.self).isFinite && wLoss.item(Float.self) >= 0)

        var pvCfg = PVTuneConfig()
        pvCfg.globalContinuousSteps = 4
        pvCfg.continuousStepsPerGroup = 3
        pvCfg.batchesPerDiscreteStep = 4
        pvCfg.continuousLR = 1e-3
        pvCfg.discreteFractions = [0.02, 0.005, 0.001, 0.0002]
        pvCfg.groupSizeBlocks = 2

        let reallocCfg = PVReallocationConfig(reallocStep: 1, maxDeltaBits: 1, minBits: 2, maxBits: 4, evalBatchCount: 2)
        var teacherWeights: [String: MLXArray] = [:]
        for (k, v) in teacherParams where k.hasSuffix(".weight") {
            let path = String(k.dropLast(".weight".count))
            teacherWeights[path] = v
        }
        let (summary, realloc) = try PVTuner.tuneWithReallocation(
            student, continuousWeightsByPath: teacherWeights, train: train, val: val,
            config: pvCfg, reallocConfig: reallocCfg)
        let report = try #require(realloc)
        #expect(report.totalEntries > 0)
        #expect(report.newBytes <= report.baseBytes)
        #expect(!report.layerProximalKLGaps.isEmpty)
        #expect(report.layerProximalKLGaps.values.contains { $0 > 0 })
        #expect(summary.trainKLAfter < summary.trainKLBefore)
        #expect(summary.valKLAfter <= summary.valKLBefore)
    }

    private static func makeSpec(
        _ key: String, kl2: Double = 1.0, depth: Double = 0.0,
        role: AccuracyFirstRoleFamily = .mlpUp, kind: AccuracyFirstLayerKind = .fullAttn
    ) -> AccuracyFirstMatrixSpec {
        AccuracyFirstMatrixSpec(
            key: key, numel: 4096, relDepth: depth, roleFamily: role, layerKind: kind,
            stats: AccuracyFirstMatrixStats(probeKL2b: kl2))
    }

    private static func teacherBatch(from teacher: any LanguageModel, tokens: [Int32], topK: Int = 16) -> PVTeacherBatch {
        let logits = teacher(LMInput.Text(tokens: MLXArray(tokens)[.newAxis]), cache: nil, state: nil).logits[0].asType(.float32)
        let logp = logits - logSumExp(logits, axis: -1, keepDims: true)
        let ids = argPartition(-logp, kth: topK - 1, axis: -1)[0..., 0 ..< topK]
        let vals = takeAlong(logp, ids, axis: -1)
        eval(ids, vals)
        return PVTeacherBatch(
            tokens: tokens, topIDs: ids.asArray(Int32.self), topLogprobs: vals.asArray(Float.self),
            seqLen: tokens.count, topK: topK)
    }
}
