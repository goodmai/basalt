import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Frontier 2027 M8 Pruning and DiT Core Tests")
struct Frontier2027M8CoreTests {
    @Test("Hypernet ternary handles zero tensor, extreme softplus, all-zero codes, and STE clipping")
    func hypernetTernaryEdgeCases() throws {
        let zeroThreshold = try HypernetTernaryCore.predictThreshold(weights: [0.0, 0.0, 0.0])
        #expect(zeroThreshold == 0.0)
        let zeroRes = try HypernetTernaryCore.quantize(weights: [0.0, 0.0, 0.0])
        #expect(zeroRes.codes == [0, 0, 0])
        #expect(zeroRes.scale == 0.0)
        #expect(zeroRes.dequantized == [0.0, 0.0, 0.0])

        let spPos = HypernetTernaryCore.softplus(100.0)
        let spNeg = HypernetTernaryCore.softplus(-100.0)
        #expect(spPos == 100.0)
        #expect(spNeg.isFinite && spNeg >= 0.0 && spNeg < 1e-40)

        let allZeroCfg = HypernetTernaryWeights(scaleWeight: 0.0, bias: 100.0)
        let suppressed = try HypernetTernaryCore.quantize(weights: [-1.0, 0.5, 1.0], hypernet: allZeroCfg)
        #expect(suppressed.codes == [0, 0, 0])
        #expect(suppressed.scale == 0.0)
        #expect(suppressed.dequantized == [0.0, 0.0, 0.0])

        let det = try HypernetTernaryCore.quantize(weights: [-2.0, -0.1, 0.1, 2.0])
        #expect(det.codes == [-1, 0, 0, 1])
        #expect(Swift.abs(det.scale - 2.0) < 1e-12)
        #expect(det.dequantized == [-2.0, 0.0, 0.0, 2.0])

        let grads = try HypernetTernaryCore.steBackward(
            upstreamGrad: [1.0, 2.0, 3.0, 4.0],
            weights: [-1.5, -1.0, 0.5, 2.0],
            clipThreshold: 1.0
        )
        #expect(grads == [0.0, 2.0, 3.0, 0.0])
    }

    @Test("Tangent V-DiT validates dt, guards zero-norm cosine, scores shifted constant zero tangent MSE, and uses strict weak order")
    func tangentVDiTCoreInvariants() throws {
        let ref = TangentTrajectoryPair(current: [1.0, 2.0, 3.0], next: [2.0, 4.0, 6.0])
        #expect(throws: TernaryAndDiTError.invalidTimestepDelta(dt: 0.0)) {
            _ = try TangentVDiTCore.evaluate(reference: ref, quantized: ref, config: TangentVDiTConfig(dt: 0.0))
        }
        #expect(throws: TernaryAndDiTError.invalidTimestepDelta(dt: -0.1)) {
            _ = try TangentVDiTCore.evaluate(reference: ref, quantized: ref, config: TangentVDiTConfig(dt: -0.1))
        }

        let shifted = TangentTrajectoryPair(current: [11.0, 12.0, 13.0], next: [12.0, 14.0, 16.0])
        let shiftedScore = try TangentVDiTCore.evaluate(reference: ref, quantized: shifted)
        #expect(shiftedScore.tangentMSE == 0.0)
        #expect(Swift.abs(shiftedScore.cosineSimilarity - 1.0) < 1e-12)
        #expect(shiftedScore.velocityMSE == 100.0)

        let flat = TangentTrajectoryPair(current: [1.0, 1.0], next: [1.0, 1.0])
        let bothZero = try TangentVDiTCore.evaluate(reference: flat, quantized: flat)
        #expect(bothZero.cosineSimilarity == 1.0)
        let moving = TangentTrajectoryPair(current: [1.0, 1.0], next: [2.0, 3.0])
        let oneZero = try TangentVDiTCore.evaluate(reference: flat, quantized: moving)
        #expect(oneZero.cosineSimilarity == 0.0)

        let tied = TangentVDiTScore(velocityMSE: 0.0, tangentMSE: 1.0, cosineSimilarity: 0.5, combinedLoss: 1.25)
        let better = TangentVDiTScore(velocityMSE: 0.0, tangentMSE: 0.5, cosineSimilarity: 0.5, combinedLoss: 0.75)
        let choice = try TangentVDiTCore.selectOptimalScale(candidates: [
            (scale: 1.2, score: tied),
            (scale: 0.8, score: tied),
            (scale: 1.0, score: better),
        ])
        #expect(choice.scale == 1.0)
        #expect(choice.candidateIndex == 2)
        let tieChoice = try TangentVDiTCore.selectOptimalScale(candidates: [
            (scale: 1.2, score: tied),
            (scale: 0.8, score: tied),
        ])
        #expect(tieChoice.scale == 0.8)
        #expect(!TangentVDiTCore.isBetter((scale: 1.0, score: tied), than: (scale: 1.0, score: tied)))
    }

    @Test("Block-permuted 2:4 enforces bijectivity, rejects invalid shapes, and balances heavy columns across quads")
    func blockPermuted24CoreInvariants() throws {
        let imp: [Float] = [10, 9, 8, 7, 2, 1, 0.5, 0.1]
        let plan = try BlockPermuted24Core.computeBalancedPermutation(colImportance: imp, blockSize: 8)
        try BlockPermuted24Core.validatePermutation(plan)
        let res = try BlockPermuted24Core.prunePermuted24(
            weights: Array(repeating: 1.0, count: 8),
            colNorms: imp,
            rows: 1,
            cols: 8,
            plan: plan
        )
        #expect(res.mask[0 ..< 4].allSatisfy { $0 })
        #expect(res.mask[4 ..< 8].allSatisfy { !$0 })

        let dup = BlockPermutationPlan(cols: 4, blockSize: 4, perm: [0, 0, 2, 3], invPerm: [0, 1, 2, 3])
        #expect(throws: PruningFrontierError.self) {
            try BlockPermuted24Core.validatePermutation(dup)
        }
        let badInv = BlockPermutationPlan(cols: 4, blockSize: 4, perm: [1, 0, 2, 3], invPerm: [0, 1, 2, 3])
        #expect(throws: PruningFrontierError.self) {
            try BlockPermuted24Core.validatePermutation(badInv)
        }
        #expect(throws: PruningFrontierError.columnsNotDivisibleByFour(cols: 6)) {
            _ = try BlockPermuted24Core.computeBalancedPermutation(colImportance: [1, 2, 3, 4, 5, 6], blockSize: 4)
        }
        #expect(throws: PruningFrontierError.invalidBlockSize(cols: 12, blockSize: 8)) {
            _ = try BlockPermuted24Core.computeBalancedPermutation(colImportance: Array(repeating: 1, count: 12), blockSize: 8)
        }
    }

    @Test("SCOUT computes stabilized KL, clips trust-region steps, adapts radius positively, and fails closed on NaN or zero gradient")
    func scoutCoreInvariants() throws {
        let same = try SCOUTCore.computeKL(teacherLogits: [1000.0, 1001.0, 999.0], studentLogits: [1000.0, 1001.0, 999.0])
        #expect(same == 0.0)
        let shifted = try SCOUTCore.computeKL(teacherLogits: [1000.0, 1002.0], studentLogits: [0.0, 2.0])
        #expect(shifted < 1e-12)

        let cfg = SCOUTConfig(
            targetKL: 0.1,
            initialRadius: 0.2,
            bounds: SCOUTRadiusBounds(minRadius: 0.01, maxRadius: 0.5, maxStepNorm: 0.15),
            factors: SCOUTAdaptationFactors(shrink: 0.5, expand: 1.5)
        )
        let clipped = try SCOUTCore.trustRegionStep(gradient: [3.0, 4.0], klDivergence: 0.01, currentRadius: 0.2, config: cfg)
        #expect(clipped.accepted)
        #expect(Swift.abs(clipped.appliedStepNorm - 0.15) < 1e-12)
        #expect(Swift.abs(clipped.nextRadius - 0.3) < 1e-12)

        let highKL = try SCOUTCore.trustRegionStep(gradient: [1.0, 0.0], klDivergence: 0.5, currentRadius: 0.2, config: cfg)
        #expect(!highKL.accepted)
        #expect(highKL.appliedStepNorm == 0.0)
        #expect(Swift.abs(highKL.nextRadius - 0.1) < 1e-12)

        let nanKL = try SCOUTCore.trustRegionStep(gradient: [1.0, 0.0], klDivergence: .nan, currentRadius: 0.2, config: cfg)
        #expect(!nanKL.accepted)
        #expect(nanKL.nextRadius.isFinite && nanKL.nextRadius > 0.0)

        let zeroGrad = try SCOUTCore.trustRegionStep(gradient: [0.0, 0.0], klDivergence: 0.01, currentRadius: 0.2, config: cfg)
        #expect(!zeroGrad.accepted)
        #expect(zeroGrad.nextRadius.isFinite && zeroGrad.nextRadius > 0.0)
    }

    @Test("ProgPrune decays monotonically with clamped progress and preserves ascending order")
    func progPruneCoreInvariants() throws {
        let cfg = ProgPruneConfig(minKeepRatio: 0.25, maxKeepRatio: 1.0, minKeepTokens: 1, scheduleExponent: 1.0)
        let scores: [Float] = [0.2, 5.0, 1.0, 4.0, 0.1, 3.0, 2.0, 0.5]
        let s0 = try ProgPruneCore.selectTokens(scores: scores, progress: -2.0, config: cfg)
        let sMid = try ProgPruneCore.selectTokens(scores: scores, progress: 0.5, config: cfg)
        let s1 = try ProgPruneCore.selectTokens(scores: scores, progress: 3.0, config: cfg)
        #expect(throws: PruningFrontierError.nonFiniteValue(label: "progress", index: 0)) {
            _ = try ProgPruneCore.selectTokens(scores: scores, progress: .nan, config: cfg)
        }

        #expect(s0.clampedProgress == 0.0)
        #expect(s1.clampedProgress == 1.0)
        #expect(s0.keptIndices.count >= sMid.keptIndices.count)
        #expect(sMid.keptIndices.count >= s1.keptIndices.count)
        #expect(s1.keptIndices == [1, 3])
        #expect(sMid.keptIndices == sMid.keptIndices.sorted())
        #expect(sMid.prunedIndices == sMid.prunedIndices.sorted())
    }

    @Test("Encode-Mix-Read bypasses pre-mix layers and handles empty single modality cleanly")
    func encodeMixReadCoreInvariants() throws {
        let cfg = EncodeMixReadConfig(
            mixStartLayer: 2,
            pruneStartLayer: 4,
            pruneConfig: ProgPruneConfig(minKeepRatio: 0.5, maxKeepRatio: 0.5, minKeepTokens: 1)
        )
        #expect(try !EncodeMixReadCore.shouldPrune(atLayer: 0, config: cfg))
        #expect(try !EncodeMixReadCore.shouldPrune(atLayer: 3, config: cfg))
        #expect(try EncodeMixReadCore.shouldPrune(atLayer: 4, config: cfg))

        let emptyVisual = try EncodeMixReadCore.planCrossModal(
            visualScores: [],
            textCount: 3,
            layer: 5,
            progress: 1.0,
            config: cfg
        )
        #expect(!emptyVisual.didPrune)
        #expect(emptyVisual.keptVisualIndices.isEmpty)
        #expect(emptyVisual.keptTextIndices == [0, 1, 2])

        let emptyText = try EncodeMixReadCore.planCrossModal(
            visualScores: [1.0, 4.0, 2.0, 3.0],
            textCount: 0,
            layer: 5,
            progress: 1.0,
            config: cfg
        )
        #expect(emptyText.didPrune)
        #expect(emptyText.keptVisualIndices == [1, 3])
        #expect(emptyText.keptTextIndices.isEmpty)
    }
}

@Suite("Frontier 2027 M8 Pruning and DiT MLX Tests", .serialized)
struct Frontier2027M8MLXTests {
    @Test("BlockPermuted24MLX matches CPU reference exactly and rejects NaN or invalid shapes")
    func blockPermuted24MLXParity() throws {
        let wHost: [Float] = [
            1.0, -3.0, 2.5, 0.2, -0.5, 4.0, 1.2, -2.0,
            0.3, 1.5, -4.5, 2.0, 3.0, -0.2, 0.8, -1.1,
        ]
        let xHost: [Float] = [
            0.5, 1.2, 0.3, 2.0, 0.7, 0.4, 1.5, 0.9,
            1.1, 0.6, 1.8, 0.2, 0.9, 1.3, 0.4, 1.0,
        ]
        let wArr = MLXArray(wHost, [2, 8])
        let xArr = MLXArray(xHost, [2, 8])
        let mlxRes = try BlockPermuted24MLX.pruneDense(weight: wArr, activations: xArr, blockSize: 8)
        let colNorms = MLX.sqrt(MLX.sum(MLX.square(xArr.asType(.float32)), axis: 0))
        eval(colNorms)
        let coreRes = try BlockPermuted24Core.prunePermuted24(
            weights: wHost,
            colNorms: colNorms.asArray(Float.self),
            rows: 2,
            cols: 8,
            plan: mlxRes.plan
        )
        #expect(mlxRes.plan.perm == coreRes.plan.perm)
        #expect(mlxRes.plan.invPerm == coreRes.plan.invPerm)
        eval(mlxRes.mask, mlxRes.prunedWeight)
        #expect(mlxRes.mask.asArray(Bool.self) == coreRes.mask)
        let expanded = mlxRes.permutedResult.expandToDense()
        let diff = MLX.max(MLX.abs(expanded - mlxRes.permutedResult.prunedWeight))
        eval(diff)
        #expect(diff.item(Float.self) == 0.0)

        let nanW = MLXArray([Float.nan, 1, 2, 3], [1, 4])
        let okX = MLXArray([Float](repeating: 1.0, count: 4), [1, 4])
        #expect(throws: PruningFrontierError.nonFiniteValue(label: "weight", index: 0)) {
            _ = try BlockPermuted24MLX.pruneDense(weight: nanW, activations: okX, blockSize: 4)
        }
        let okW = MLXArray([Float](repeating: 1.0, count: 6), [1, 6])
        let sixX = MLXArray([Float](repeating: 1.0, count: 6), [1, 6])
        #expect(throws: PruningFrontierError.columnsNotDivisibleByFour(cols: 6)) {
            _ = try BlockPermuted24MLX.pruneDense(weight: okW, activations: sixX, blockSize: 4)
        }
    }

    @Test("HypernetTernaryMLX matches core exactly, preserves float dtype, and rejects int or empty tensors")
    func hypernetTernaryMLXParity() throws {
        let host: [Float] = [-2.0, -0.3, 0.0, 0.2, 1.5, 3.0]
        let f16 = MLXArray(host, [2, 3]).asType(.float16)
        let mlxRes = try HypernetTernaryMLX.quantize(f16)
        eval(f16)
        let coreRes = try HypernetTernaryCore.quantize(weights: f16.asType(.float32).asArray(Float.self).map(Double.init))
        #expect(mlxRes.dequantized.dtype == .float16)
        #expect(mlxRes.codes.asArray(Int8.self) == coreRes.codes)
        #expect(Swift.abs(mlxRes.scale - coreRes.scale) <= 1e-6)
        #expect(Swift.abs(mlxRes.threshold - coreRes.threshold) <= 1e-6)

        let f32 = MLXArray(host, [2, 3])
        let f32Res = try HypernetTernaryMLX.quantize(f32)
        let maxDiff = maxAbsDiff(
            f32Res.dequantized.asArray(Float.self),
            coreRes.dequantized.map(Float.init)
        )
        #expect(maxDiff <= 1e-6)

        let upGrad = MLXArray([Float(1), 2, 3, 4, 5, 6], [2, 3])
        let steOut = try HypernetTernaryMLX.steBackward(upstreamGrad: upGrad, weight: f32, clipThreshold: 1.5)
        let coreSTE = try HypernetTernaryCore.steBackward(
            upstreamGrad: upGrad.asArray(Float.self).map(Double.init),
            weights: host.map(Double.init),
            clipThreshold: 1.5
        )
        #expect(maxAbsDiff(steOut.asArray(Float.self), coreSTE.map(Float.init)) <= 1e-6)

        #expect(throws: TernaryAndDiTError.self) {
            _ = try HypernetTernaryMLX.quantize(MLXArray([Int32(1), Int32(2)]))
        }
        #expect(throws: TernaryAndDiTError.emptyInput(label: "weight")) {
            _ = try HypernetTernaryMLX.quantize(MLXArray.zeros([0, 2], dtype: .float32))
        }
    }

    @Test("TangentVDiTPTQMLX improves or matches baseline RTN on TinyModel kandinskyCrossDiT and rounds preScale to BF16")
    func tangentVDiTPTQOnTinyKandinsky() throws {
        let model = try #require(try TinyModel.make(.kandinskyCrossDiT) as? KandinskyCrossDiTModel)
        let weight = model.blocks[0].selfQKV.weight
        let inF = weight.dim(1)
        let curr = MLXArray((0 ..< (4 * inF)).map { Float(Foundation.sin(Double($0) * 0.13)) }, [4, inF])
        let next = curr + MLXArray((0 ..< (4 * inF)).map { Float(Foundation.cos(Double($0) * 0.07) * 0.05) }, [4, inF])
        let acts = TangentActivationPair(current: curr, next: next)

        let mseOnly = TangentVDiTConfig(dt: 1e-2, mseWeight: 1.0, cosineWeight: 0.0)
        let baseReq = TangentVDiTQuantRequest(
            format: TangentVDiTQuantFormat(bits: 4, groupSize: 64, mode: .affine, saveDType: .bfloat16),
            transform: TangentVDiTTransform(hadamardBlock: 32, balanceAlpha: 0.75),
            candidateScales: [1.0],
            tangentConfig: mseOnly
        )
        let optReq = TangentVDiTQuantRequest(
            format: baseReq.format,
            transform: baseReq.transform,
            candidateScales: [0.85, 0.95, 1.0, 1.05, 1.15],
            tangentConfig: mseOnly
        )
        let baseline = try TangentVDiTPTQMLX.quantizeLinear(weight: weight, activations: acts, request: baseReq)
        let optimized = try TangentVDiTPTQMLX.quantizeLinear(weight: weight, activations: acts, request: optReq)
        #expect(optimized.preScale.dtype == .bfloat16)
        #expect(optimized.dequantizedWeight.shape == weight.shape)
        #expect(optimized.dequantizedWeight.dtype == weight.dtype)
        #expect(optimized.choice.score.tangentMSE <= baseline.choice.score.tangentMSE)

        let badHadamard = TangentVDiTQuantRequest(
            format: TangentVDiTQuantFormat(bits: 4, groupSize: 32, mode: .affine, saveDType: .bfloat16),
            transform: TangentVDiTTransform(hadamardBlock: 128, balanceAlpha: 0.75)
        )
        #expect(throws: TernaryAndDiTError.self) {
            _ = try TangentVDiTPTQMLX.quantizeLinear(weight: weight, activations: acts, request: badHadamard)
        }
    }

    @Test("TokenPruningMLX and SCOUTStepMLX match core references within 1e-6")
    func tokenPruningAndSCOUTMLXParity() throws {
        let visual = MLXArray((0 ..< 16).map(Float.init), [1, 4, 4])
        let text = MLXArray((0 ..< 8).map(Float.init), [1, 2, 4])
        let scores = MLXArray([Float(0.5), 3.0, 1.0, 2.5])
        let cfg = EncodeMixReadConfig(
            mixStartLayer: 1,
            pruneStartLayer: 2,
            pruneConfig: ProgPruneConfig(minKeepRatio: 0.5, maxKeepRatio: 0.5, minKeepTokens: 1)
        )
        let bypass = try TokenPruningMLX.applyEncodeMixRead(
            batch: CrossModalBatch(visualTokens: visual, textTokens: text, visualScores: scores),
            layer: 1,
            progress: 1.0,
            config: cfg
        )
        #expect(!bypass.didPrune)
        #expect(bypass.visualTokens.dim(1) == 4)

        let pruned = try TokenPruningMLX.applyEncodeMixRead(
            batch: CrossModalBatch(visualTokens: visual, textTokens: text, visualScores: scores),
            layer: 2,
            progress: 1.0,
            config: cfg
        )
        #expect(pruned.didPrune)
        #expect(pruned.keptVisualIndices == [1, 3])
        #expect(pruned.visualTokens.shape == [1, 2, 4])
        #expect(pruned.textTokens.shape == [1, 2, 4])

        let emptyVisualBatch = CrossModalBatch(
            visualTokens: MLXArray.zeros([1, 0, 4], dtype: .float32),
            textTokens: text,
            visualScores: MLXArray.zeros([0], dtype: .float32)
        )
        let emptyOut = try TokenPruningMLX.applyEncodeMixRead(batch: emptyVisualBatch, layer: 2, progress: 1.0, config: cfg)
        #expect(!emptyOut.didPrune)
        #expect(emptyOut.visualTokens.shape == [1, 0, 4])

        let progOut = try TokenPruningMLX.selectProgPrune(tokens: visual, scores: scores, progress: 1.0, config: cfg.pruneConfig)
        #expect(progOut.selection.keptIndices == [1, 3])
        #expect(progOut.prunedTokens.shape == [1, 2, 4])

        let tLogits = MLXArray([Float(1.0), 2.5, -0.5, 0.2])
        let sLogits = MLXArray([Float(0.8), 2.0, -0.2, 0.4])
        let grad = MLXArray([Float(0.4), -0.3, 0.1, 0.2])
        let scoutCfg = SCOUTConfig(targetKL: 0.5, initialRadius: 0.2)
        let mlxKL = try SCOUTStepMLX.computeKL(teacherLogits: tLogits, studentLogits: sLogits)
        let coreKL = try SCOUTCore.computeKL(
            teacherLogits: tLogits.asArray(Float.self).map(Double.init),
            studentLogits: sLogits.asArray(Float.self).map(Double.init)
        )
        #expect(Swift.abs(mlxKL - coreKL) <= 1e-6)
        let (step, decision) = try SCOUTStepMLX.evaluateAndStep(
            teacherLogits: tLogits,
            studentLogits: sLogits,
            gradient: grad,
            currentRadius: 0.2,
            config: scoutCfg
        )
        let coreDecision = try SCOUTCore.trustRegionStep(
            gradient: grad.asArray(Float.self).map(Double.init),
            klDivergence: coreKL,
            currentRadius: 0.2,
            config: scoutCfg
        )
        #expect(decision.accepted == coreDecision.accepted)
        #expect(maxAbsDiff(step.asArray(Float.self), coreDecision.appliedStep.map(Float.init)) <= 1e-6)
    }

    private func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        precondition(lhs.count == rhs.count)
        var peak: Float = 0.0
        for i in lhs.indices {
            peak = Swift.max(peak, Swift.abs(lhs[i] - rhs[i]))
        }
        return peak
    }
}
