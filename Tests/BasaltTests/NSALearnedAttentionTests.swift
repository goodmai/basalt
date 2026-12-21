import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Native Sparse Attention learned compression MLP, per-head gates, and serve KV hook (#816)", .serialized)
struct NSALearnedAttentionTests {
    private static func deterministicPattern(_ count: Int, mul: Int, mod: Int, scale: Float) -> [Float] {
        let half = mod / 2
        return (0 ..< count).map { Float(($0 * mul) % mod - half) * scale }
    }

    @Test("NSALearnedConfig validates geometry, rejects invalid strides and Int overflow, and round-trips Codable")
    func configValidationOverflowAndCodable() throws {
        let validConfigs = [
            NSALearnedConfig(hiddenSize: 64, numHeads: 4, numKVHeads: 2, blockSize: 16, blockStride: 8, causal: true)
                .withRouting(topBlocks: 2, slidingWindow: 16),
            NSALearnedConfig(hiddenSize: 32, numHeads: 4, numKVHeads: 4, blockSize: 8, blockStride: 8, causal: false)
                .withRouting(topBlocks: 3, slidingWindow: 6),
            NSALearnedConfig { cfg in
                cfg.hiddenSize = 48
                cfg.numHeads = 6
                cfg.numKVHeads = 2
                cfg.blockSize = 12
                cfg.blockStride = 5
                cfg.topBlocks = 2
                cfg.slidingWindow = 9
                cfg.causal = true
            },
        ]
        for valid in validConfigs {
            try valid.validate()
            let encoded = try JSONEncoder().encode(valid)
            let decoded = try JSONDecoder().decode(NSALearnedConfig.self, from: encoded)
            #expect(decoded == valid)
        }

        let invalidConfigs = [
            NSALearnedConfig(hiddenSize: 0, numHeads: 4, numKVHeads: 2),
            NSALearnedConfig(hiddenSize: 64, numHeads: 0, numKVHeads: 2),
            NSALearnedConfig(hiddenSize: 64, numHeads: 4, numKVHeads: 0),
            NSALearnedConfig(hiddenSize: 65, numHeads: 4, numKVHeads: 2),
            NSALearnedConfig(hiddenSize: 64, numHeads: 4, numKVHeads: 3),
            NSALearnedConfig(hiddenSize: 64, numHeads: 4, numKVHeads: 2, blockSize: 0, blockStride: 1),
            NSALearnedConfig(hiddenSize: 64, numHeads: 4, numKVHeads: 2, blockSize: 8, blockStride: 0),
            NSALearnedConfig(hiddenSize: 64, numHeads: 4, numKVHeads: 2, blockSize: 8, blockStride: 9),
            NSALearnedConfig(hiddenSize: 64, numHeads: 4, numKVHeads: 2).withRouting(topBlocks: 0, slidingWindow: 8),
            NSALearnedConfig(hiddenSize: 64, numHeads: 4, numKVHeads: 2).withRouting(topBlocks: 2, slidingWindow: 0),
            NSALearnedConfig(hiddenSize: Int.max, numHeads: 1, numKVHeads: 1, blockSize: 4, blockStride: 4),
            NSALearnedConfig(hiddenSize: Int.max / 2, numHeads: Int.max / 2, numKVHeads: 1, blockSize: 4, blockStride: 4),
            NSALearnedConfig(hiddenSize: 64, numHeads: 4, numKVHeads: 2, blockSize: 8, blockStride: 4)
                .withRouting(topBlocks: Int.max / 2, slidingWindow: 8),
        ]
        for bad in invalidConfigs {
            #expect(throws: BasaltError.self) { try bad.validate() }
            #expect(throws: BasaltError.self) { _ = try NSALearnedAttention(config: bad) }
        }

        #expect(throws: BasaltError.self) { _ = try NSACompressionMLP(blockSize: 4, blockStride: 5, headDim: 16) }
        #expect(throws: BasaltError.self) { _ = try NSACompressionMLP(blockSize: Int.max / 2, blockStride: 1, headDim: 4) }
        #expect(throws: BasaltError.self) { _ = try NSAGateProjection(hiddenSize: 32, numHeads: Int.max / 2) }
        #expect(throws: BasaltError.self) { _ = try NSALearnedCore.blockCount(seqLen: -1, blockSize: 4, stride: 4) }
        #expect(throws: BasaltError.self) { _ = try NSALearnedCore.blockCount(seqLen: 10, blockSize: 4, stride: 5) }
        #expect(throws: BasaltError.self) { _ = try NSALearnedCore.sigmoidGateWeights(logits: [0.1, 0.2]) }
        #expect(throws: BasaltError.self) { _ = try NSALearnedCore.sigmoidGateWeights(logits: [0.1, .nan, 0.3]) }
        #expect(throws: BasaltError.self) {
            _ = try NSALearnedCore.combineThreeBranches(
                compressed: [1, 2], selected: [1], window: [1, 2], gates: [[0.5, 0.5, 0.5]], headDim: 2
            )
        }
    }
}

extension NSALearnedAttentionTests {
    @Test("Learned 3-branch gated output matches independent per-branch reference within 1e-4 FP32")
    func learnedThreeBranchParityAgainstIndependentReference() throws {
        let (batch, seqLen, hiddenSize, numHeads, numKVHeads) = (2, 12, 64, 4, 2)
        for causal in [true, false] {
            let config = NSALearnedConfig(
                hiddenSize: hiddenSize,
                numHeads: numHeads,
                numKVHeads: numKVHeads,
                blockSize: 4,
                blockStride: 4,
                causal: causal
            ).withRouting(topBlocks: 2, slidingWindow: 4)
            let (layer, hidden) = try withRandomState(MLXRandom.RandomState(seed: causal ? 81611 : 81612)) {
                let mod = try NSALearnedAttention(config: config)
                let x = MLXArray(
                    Self.deterministicPattern(batch * seqLen * hiddenSize, mul: 17, mod: 31, scale: 0.08),
                    [batch, seqLen, hiddenSize]
                )
                eval(mod, x)
                return (mod, x)
            }
            let detailed = try layer.forwardDetailed(hidden, useMetal: false)
            try Self.assertThreeBranchCPUParity(layer: layer, hidden: hidden, detailed: detailed)

            let manualOut = try Self.independentManualForward(layer: layer, hidden: hidden)
            eval(manualOut)
            #expect(abs(detailed.output - manualOut).max().item(Float.self) <= 1e-4)

            if causal {
                try Self.assertCausalNonLeakage(layer: layer, hidden: hidden, baseline: detailed.output, split: 6)
            }
        }
    }

    @Test("Non-divisible sequence lengths and strided overlapping blocks preserve shapes, parity, and causality")
    func nonDivisibleAndStridedOverlappingBlocksParity() throws {
        let cases: [(seqLen: Int, blockSize: Int, stride: Int, expectedBlocks: Int, expectedPadded: Int)] = [
            (5, 8, 4, 1, 8),
            (13, 8, 4, 3, 16),
            (17, 4, 3, 6, 19),
        ]
        for (idx, tc) in cases.enumerated() {
            let count = try NSALearnedCore.blockCount(seqLen: tc.seqLen, blockSize: tc.blockSize, stride: tc.stride)
            let padded = try NSALearnedCore.paddedLength(seqLen: tc.seqLen, blockSize: tc.blockSize, stride: tc.stride)
            #expect(count == tc.expectedBlocks)
            #expect(padded == tc.expectedPadded)

            let config = NSALearnedConfig(
                hiddenSize: 32,
                numHeads: 4,
                numKVHeads: 2,
                blockSize: tc.blockSize,
                blockStride: tc.stride,
                causal: true
            ).withRouting(topBlocks: 2, slidingWindow: 5)
            let (layer, hidden) = try withRandomState(MLXRandom.RandomState(seed: UInt64(81620 + idx))) {
                let mod = try NSALearnedAttention(config: config)
                let x = MLXArray(
                    Self.deterministicPattern(1 * tc.seqLen * 32, mul: 13 + idx * 2, mod: 29, scale: 0.09),
                    [1, tc.seqLen, 32]
                )
                eval(mod, x)
                return (mod, x)
            }
            let k = layer.kProj(hidden).reshaped(1, tc.seqLen, 2, 8).swappedAxes(1, 2)
            let blocks = try layer.compressionMLP.extractBlocks(k)
            let detailed = try layer.forwardDetailed(hidden, useMetal: false)
            eval(blocks, detailed.output)
            #expect(blocks.shape == [1, 2, tc.expectedBlocks, tc.blockSize, 8])
            #expect(detailed.output.shape == [1, tc.seqLen, 32])
            #expect(detailed.compressionWeights.dim(3) == tc.expectedBlocks)
            #expect(detailed.output.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite })
            try Self.assertThreeBranchCPUParity(layer: layer, hidden: hidden, detailed: detailed)
            try Self.assertCausalNonLeakage(layer: layer, hidden: hidden, baseline: detailed.output, split: max(1, tc.seqLen / 2))
        }
    }
}

extension NSALearnedAttentionTests {
    @Test("SageMXKVCache NSA hook overrides fixed scalar gates and mean centroids deterministically while keeping default compatibility")
    func sageMXKVCacheNSALearnedHookIntegration() throws {
        let (batch, qHeads, kvHeads, lQ, lK, headDim) = (1, 4, 2, 4, 70, 32)
        let scale = 1.0 / Float(headDim).squareRoot()
        let q = MLXArray(Self.deterministicPattern(batch * qHeads * lQ * headDim, mul: 17, mod: 31, scale: 0.1), [batch, qHeads, lQ, headDim])
        let k = MLXArray(Self.deterministicPattern(batch * kvHeads * lK * headDim, mul: 13, mod: 29, scale: 0.1), [batch, kvHeads, lK, headDim])
        let v = MLXArray(Self.deterministicPattern(batch * kvHeads * lK * headDim, mul: 11, mod: 23, scale: 0.1), [batch, kvHeads, lK, headDim])

        let cache = SageMXKVCache(mode: .nsa(topBlocks: 2, window: 12))
        let (cachedK, cachedV) = cache.base.update(keys: k, values: v)
        cache.indexNSACentroids(keys: cachedK, values: cachedV)
        let cfg = BlockSparseRoutingMetal.Config(
            blockSize: SageMXKVCache.blockTokens, topBlocks: 2, slidingWindow: 12, scale: scale, causal: true)

        let defaultOut = cache.nsaAttention(queries: q, keys: cachedK, values: cachedV, config: cfg)
        let directOut = BlockSparseRoutingMetal.nsaThreeBranchAttention(q: q, k: cachedK, v: cachedV, config: cfg)
        eval(defaultOut, directOut)
        #expect(abs(defaultOut - directOut).max().item(Float.self) <= 1e-5)

        let (compMLP, stridedMLP, gateProj) = try withRandomState(MLXRandom.RandomState(seed: 81631)) {
            let c1 = try NSACompressionMLP(blockSize: 16, blockStride: 16, headDim: headDim)
            let c2 = try NSACompressionMLP(blockSize: 16, blockStride: 8, headDim: headDim)
            let gp = try NSAGateProjection(hiddenSize: 64, numHeads: qHeads)
            eval(c1, c2, gp)
            return (c1, c2, gp)
        }
        let queryHidden = MLXArray(Self.deterministicPattern(batch * lQ * 64, mul: 19, mod: 37, scale: 0.25), [batch, lQ, 64])
        let learnedGates = try gateProj(queryHidden)
        let fixedOverride = cache.nsaAttention(
            queries: q, keys: cachedK, values: cachedV, config: cfg, branchGates: learnedGates)
        let compOnlyGates = broadcast(MLXArray([Float(1), 0, 0]).reshaped(1, 1, 1, 3), to: [batch, qHeads, lQ, 3])
        let selOnlyGates = broadcast(MLXArray([Float(0), 1, 0]).reshaped(1, 1, 1, 3), to: [batch, qHeads, lQ, 3])
        let winOnlyGates = broadcast(MLXArray([Float(0), 0, 1]).reshaped(1, 1, 1, 3), to: [batch, qHeads, lQ, 3])
        let compOnly = cache.nsaAttention(queries: q, keys: cachedK, values: cachedV, config: cfg, branchGates: compOnlyGates)
        let selOnly = cache.nsaAttention(queries: q, keys: cachedK, values: cachedV, config: cfg, branchGates: selOnlyGates)
        let winOnly = cache.nsaAttention(queries: q, keys: cachedK, values: cachedV, config: cfg, branchGates: winOnlyGates)
        let (g0, g1, g2) = gateProj.splitGates(learnedGates)
        let manualGated = g0 * compOnly + g1 * selOnly + g2 * winOnly
        eval(fixedOverride, manualGated)
        #expect(abs(fixedOverride - manualGated).max().item(Float.self) <= 1e-4)
        #expect(abs(fixedOverride - defaultOut).max().item(Float.self) > 1e-4)

        let learnedOut1 = cache.nsaAttention(
            queries: q, keys: cachedK, values: cachedV, config: cfg,
            learnedCompression: compMLP, branchGates: learnedGates)
        let learnedOut2 = cache.nsaAttention(
            queries: q, keys: cachedK, values: cachedV, config: cfg,
            learnedCompression: compMLP, branchGates: learnedGates)
        let stridedOut = cache.nsaAttention(
            queries: q, keys: cachedK, values: cachedV, config: cfg,
            learnedCompression: stridedMLP, branchGates: learnedGates)
        eval(learnedOut1, learnedOut2, stridedOut)
        #expect(abs(learnedOut1 - learnedOut2).max().item(Float.self) == 0)
        #expect(abs(learnedOut1 - fixedOverride).max().item(Float.self) > 1e-4)
        #expect(stridedOut.shape == q.shape)
        #expect(stridedOut.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite })
    }

    @Test("NSALearnedTrainer valueAndGrad flows finite gradients into compression MLP and gates, reduces loss, and rejects NaN without mutating weights")
    func trainerValueAndGradAndNaNProtection() throws {
        let config = NSALearnedConfig(
            hiddenSize: 64,
            numHeads: 2,
            numKVHeads: 1,
            blockSize: 4,
            blockStride: 2,
            causal: true
        ).withRouting(topBlocks: 2, slidingWindow: 4)

        let (model, hidden, targets) = try withRandomState(MLXRandom.RandomState(seed: 81641)) {
            let mod = try NSALearnedAttention(config: config)
            let x = MLXArray(Self.deterministicPattern(1 * 10 * 64, mul: 17, mod: 31, scale: 0.12), [1, 10, 64])
            let y = MLXArray(Self.deterministicPattern(1 * 10 * 64, mul: 23, mod: 29, scale: 0.12), [1, 10, 64])
            eval(mod, x, y)
            return (mod, x, y)
        }
        let initialPos = model.compressionMLP.intraBlockPos.asType(.float32).asArray(Float.self)
        let initialKeyW = model.compressionMLP.keyFC1.weight.asType(.float32).asArray(Float.self)
        let initialValW = model.compressionMLP.valueFC1.weight.asType(.float32).asArray(Float.self)
        let initialGateW = model.gateProj.proj.weight.asType(.float32).asArray(Float.self)

        let optimizer = Adam(learningRate: 3e-3)
        let first = try NSALearnedTrainer.trainingStep(
            model: model, hiddenStates: hidden, targets: targets, optimizer: optimizer)
        #expect(first.loss.isFinite && first.loss > 0)
        #expect(first.compressionGradNorm.isFinite && first.compressionGradNorm > 0)
        #expect(first.gateGradNorm.isFinite && first.gateGradNorm > 0)

        var latest = first
        for _ in 0 ..< 20 {
            latest = try NSALearnedTrainer.trainingStep(
                model: model, hiddenStates: hidden, targets: targets, optimizer: optimizer)
        }
        #expect(latest.loss.isFinite)
        #expect(latest.loss < first.loss)

        eval(model)
        #expect(model.compressionMLP.intraBlockPos.asType(.float32).asArray(Float.self) != initialPos)
        #expect(model.compressionMLP.keyFC1.weight.asType(.float32).asArray(Float.self) != initialKeyW)
        #expect(model.compressionMLP.valueFC1.weight.asType(.float32).asArray(Float.self) != initialValW)
        #expect(model.gateProj.proj.weight.asType(.float32).asArray(Float.self) != initialGateW)

        let beforeNaN = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened().map { key, arr in
            eval(arr)
            return (key, arr.asType(.float32).asArray(Float.self))
        })
        var nanHost = hidden.asType(.float32).asArray(Float.self)
        nanHost[0] = .nan
        let nanHidden = MLXArray(nanHost, hidden.shape)
        #expect(throws: BasaltError.self) {
            _ = try NSALearnedTrainer.trainingStep(
                model: model, hiddenStates: nanHidden, targets: targets, optimizer: optimizer)
        }
        eval(model)
        for (key, arr) in model.trainableParameters().flattened() {
            let after = arr.asType(.float32).asArray(Float.self)
            #expect(after == beforeNaN[key])
        }
    }
}

extension NSALearnedAttentionTests {
    private static func assertThreeBranchCPUParity(
        layer: NSALearnedAttention,
        hidden: MLXArray,
        detailed: NSALearnedBranchOutputs
    ) throws {
        let gateLogits = try layer.gateProj.logits(hidden)
        eval(detailed.preProjection, detailed.compressed, detailed.selected, detailed.window, detailed.gates, gateLogits)
        let cpuGates = try NSALearnedCore.sigmoidGateWeights(logits: gateLogits.asType(.float32).asArray(Float.self))
        let mlxGates = detailed.gates.asType(.float32).asArray(Float.self)
        var maxGateErr: Float = 0
        for (rowIndex, row) in cpuGates.enumerated() {
            for branch in 0 ..< 3 {
                maxGateErr = max(maxGateErr, abs(row[branch] - mlxGates[rowIndex * 3 + branch]))
            }
        }
        #expect(maxGateErr <= 1e-5)

        let refPre = try NSALearnedCore.combineThreeBranches(
            compressed: detailed.compressed.asType(.float32).asArray(Float.self),
            selected: detailed.selected.asType(.float32).asArray(Float.self),
            window: detailed.window.asType(.float32).asArray(Float.self),
            gates: cpuGates,
            headDim: layer.config.headDim
        )
        let mlxPre = detailed.preProjection.asType(.float32).asArray(Float.self)
        let preErr = zip(refPre, mlxPre).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        #expect(preErr <= 1e-4)
    }

    private static func assertCausalNonLeakage(
        layer: NSALearnedAttention,
        hidden: MLXArray,
        baseline: MLXArray,
        split: Int
    ) throws {
        let seqLen = hidden.dim(1)
        let perturbed = concatenated([
            hidden[0..., 0 ..< split, 0...],
            hidden[0..., split ..< seqLen, 0...] + Float(25.0),
        ], axis: 1)
        let perturbedOut = try layer(perturbed, useMetal: false)
        eval(baseline, perturbedOut)
        let leakErr = abs(baseline[0..., 0 ..< split, 0...] - perturbedOut[0..., 0 ..< split, 0...]).max().item(Float.self)
        #expect(leakErr <= 1e-5)
    }

    private static func independentManualForward(
        layer: NSALearnedAttention,
        hidden: MLXArray
    ) throws -> MLXArray {
        let cfg = layer.config
        let batch = hidden.dim(0)
        let seqLen = hidden.dim(1)
        let q = layer.qProj(hidden).reshaped(batch, seqLen, cfg.numHeads, cfg.headDim).swappedAxes(1, 2).asType(.float32)
        let k = layer.kProj(hidden).reshaped(batch, seqLen, cfg.numKVHeads, cfg.headDim).swappedAxes(1, 2).asType(.float32)
        let v = layer.vProj(hidden).reshaped(batch, seqLen, cfg.numKVHeads, cfg.headDim).swappedAxes(1, 2).asType(.float32)
        let (kComp, vComp) = try layer.compressionMLP(keys: k, values: v)
        let totalKV = batch * cfg.numKVHeads
        let qGrouped = q.reshaped(totalKV, cfg.gqaGroupSize, seqLen, cfg.headDim)
        let kC = kComp.asType(.float32).reshaped(totalKV, 1, -1, cfg.headDim)
        let vC = vComp.asType(.float32).reshaped(totalKV, 1, -1, cfg.headDim)
        let numBlocks = kComp.dim(2)
        let compLogits = matmul(qGrouped, kC.swappedAxes(-1, -2)) * cfg.attentionScale
        let compMask: MLXArray
        if cfg.causal {
            let qPos = MLXArray(Int32(0) ..< Int32(seqLen)).reshaped(1, 1, seqLen, 1)
            let bId = MLXArray(Int32(0) ..< Int32(numBlocks)).reshaped(1, 1, 1, numBlocks)
            let bEnd = MLX.minimum(bId * Int32(cfg.blockStride) + Int32(cfg.blockSize), MLXArray(Int32(seqLen))) - Int32(1)
            compMask = bEnd .<= qPos
        } else {
            compMask = compLogits .!= MLXArray(-Float.infinity)
        }
        let pCmp = NSALearnedAttention.maskedSoftmax(compLogits, valid: compMask)
        let oCmp = matmul(pCmp, vC).reshaped(batch, cfg.numHeads, seqLen, cfg.headDim)
        let selected = BlockSparseRoutingMetal.selectNSABlocks(
            compWeights: pCmp, blockSize: cfg.blockSize, topBlocks: cfg.topBlocks, lK: seqLen, causal: cfg.causal, qOffset: 0)
        let oSlc = BlockSparseRoutingMetal.sparseSelectedAttention(
            q: q, k: k, v: v, selectedBlocks: selected,
            options: BlockSparseRoutingMetal.SparseOptions(
                blockSize: cfg.blockSize, scale: cfg.attentionScale, causal: cfg.causal, qOffset: 0, useMetal: false)
        ).asType(.float32)
        let wLogits = matmul(qGrouped, k.reshaped(totalKV, 1, seqLen, cfg.headDim).swappedAxes(-1, -2)) * cfg.attentionScale
        let qPos = MLXArray(Int32(0) ..< Int32(seqLen)).reshaped(1, 1, seqLen, 1)
        let kPos = MLXArray(Int32(0) ..< Int32(seqLen)).reshaped(1, 1, 1, seqLen)
        let left = Int32((cfg.slidingWindow - 1) / 2)
        let right = Int32(cfg.slidingWindow - 1) - left
        let winValid = cfg.causal
            ? ((kPos .<= qPos) .&& (kPos .> (qPos - Int32(cfg.slidingWindow))))
            : ((kPos .>= (qPos - left)) .&& (kPos .<= (qPos + right)))
        let oWin = matmul(NSALearnedAttention.maskedSoftmax(wLogits, valid: winValid), v.reshaped(totalKV, 1, seqLen, cfg.headDim))
            .reshaped(batch, cfg.numHeads, seqLen, cfg.headDim)
        let gates = try layer.gateProj(hidden).asType(.float32)
        let (g0, g1, g2) = layer.gateProj.splitGates(gates)
        let pre = (g0 * oCmp + g1 * oSlc + g2 * oWin).swappedAxes(1, 2).reshaped(batch, seqLen, cfg.hiddenSize)
        return layer.oProj(pre)
    }
}
