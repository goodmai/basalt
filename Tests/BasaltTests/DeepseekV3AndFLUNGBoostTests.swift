import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Track T2 DeepseekV3 Metal decode boost parity (#1307, #228)", .serialized)
struct DeepseekV3BoostTests {
    private static func copyIntoBasalt(_ stock: DeepseekV3Model, configData: Data, quantized: Bool) throws -> BasaltDeepseekV3Model {
        let cfg = try JSONDecoder.json5().decode(BasaltDeepseekV3Configuration.self, from: configData)
        let fast = BasaltDeepseekV3Model(cfg)
        let weights = Dictionary(uniqueKeysWithValues: stock.parameters().flattened())
        let sanitized = fast.sanitize(weights: weights)
        if quantized {
            quantize(model: fast, groupSize: 32, bits: 4, mode: .affine) { path, _ in
                sanitized["\(path).scales"] != nil
            }
        }
        try fast.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)
        fast.train(false)
        try fast.prepare()
        eval(fast)
        return fast
    }

    @Test("DeepseekV3MoEGateKernel matches stock sigmoid top-k routing with exact expert indices and weights",
          arguments: [(8, 2, true, Float(1.0), 1), (64, 4, true, Float(1.0), 1), (64, 4, false, Float(2.5), 11), (128, 8, true, Float(1.5), 4)])
    func moeGateKernelParity(spec: (Int, Int, Bool, Float, Int)) {
        let (experts, topK, normProb, scale, rows) = spec
        let (logits, bias) = withRandomState(MLXRandom.RandomState(seed: 2026)) {
            (
                MLXRandom.normal([1, rows, experts]).asType(.float32),
                (MLXRandom.normal([experts]) * 0.1).asType(.float32)
            )
        }
        #expect(DeepseekV3MoEGateKernel.canUse(logits: logits, bias: bias, nGroup: 1, topK: topK))
        let (actualIdx, actualW) = DeepseekV3MoEGateKernel.run(
            logits: logits, bias: bias, topK: topK, normTopkProb: normProb, routedScalingFactor: scale
        )
        let orig = sigmoid(logits)
        let biased = orig + bias
        let refIdx = argPartition(-biased, kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
        var refW = takeAlong(orig, refIdx, axis: -1)
        if topK > 1, normProb {
            refW = refW / refW.sum(axis: -1, keepDims: true)
        }
        refW = refW * scale
        eval(actualIdx, actualW, refIdx, refW)
        let gotI = actualIdx.reshaped(rows, topK).asArray(UInt32.self).map(Int.init)
        let gotW = actualW.reshaped(rows, topK).asArray(Float.self)
        let expI = refIdx.reshaped(rows, topK).asArray(Int32.self).map(Int.init)
        let expW = refW.reshaped(rows, topK).asArray(Float.self)
        for row in 0 ..< rows {
            let base = row * topK
            let gotMap = Dictionary(uniqueKeysWithValues: (0 ..< topK).map { (gotI[base + $0], gotW[base + $0]) })
            let expMap = Dictionary(uniqueKeysWithValues: (0 ..< topK).map { (expI[base + $0], expW[base + $0]) })
            #expect(Set(gotMap.keys) == Set(expMap.keys), "row \(row) expert set mismatch")
            for (k, v) in expMap {
                #expect(abs((gotMap[k] ?? -999) - v) < 1e-5, "row \(row) expert \(k) weight drift")
            }
        }
    }

    @Test("BasaltDeepseekV3Model matches stock MLXLLM DeepseekV3Model across float, quantized, low-rank Q, and combined kv_b_proj variants",
          arguments: [LatentMLA.Variant.base, .lowRankQuery, .quantizedPerHead, .quantizedCombined])
    func basaltDeepseekV3MatchesStock(variant: LatentMLA.Variant) throws {
        let configData = try LatentMLA.config(variant)
        let stock = try LatentMLA.model(variant)
        if variant == .base {
            quantize(model: stock, groupSize: 32, bits: 4, mode: .affine) { _, module in
                module is Linear || module is SwitchLinear
            }
            eval(stock)
        }
        let isQuant = variant == .base || variant == .quantizedPerHead || variant == .quantizedCombined
        let fast = try Self.copyIntoBasalt(stock, configData: configData, quantized: isQuant)

        let prompt = LatentMLA.prompt(18)
        let stockCache = try stock.newCache(parameters: nil)
        let fastCache = try fast.newCache(parameters: nil)
        var stockLast = stock(MLXArray(prompt)[.newAxis], cache: stockCache).asType(.float32)
        var fastLast = fast(MLXArray(prompt)[.newAxis], cache: fastCache).asType(.float32)
        let prefillGap = LatentMLA.relativeGap(fastLast, stockLast)
        #expect(prefillGap < 2e-3, "\(variant) prefill gap \(prefillGap)")
        #expect(argMax(fastLast, axis: -1).asArray(Int32.self) == argMax(stockLast, axis: -1).asArray(Int32.self))

        var stockTokens: [Int32] = []
        var fastTokens: [Int32] = []
        for _ in 0 ..< 16 {
            let sTok = argMax(stockLast[0, -1], axis: -1).item(Int32.self)
            let fTok = argMax(fastLast[0, -1], axis: -1).item(Int32.self)
            stockTokens.append(sTok)
            fastTokens.append(fTok)
            stockLast = stock(MLXArray([sTok])[.newAxis], cache: stockCache).asType(.float32)
            fastLast = fast(MLXArray([fTok])[.newAxis], cache: fastCache).asType(.float32)
            let stepGap = LatentMLA.relativeGap(fastLast, stockLast)
            #expect(stepGap < 2e-3, "\(variant) decode gap \(stepGap)")
        }
        #expect(fastTokens == stockTokens)
    }

    @Test("BasaltDeepseekV3Model invalidates fused weight packs on parameter update (DJ-13)")
    func deepseekV3InvalidationFreshness() throws {
        let configData = try LatentMLA.config(.base)
        let stock = try LatentMLA.model(.base)
        let fast = try Self.copyIntoBasalt(stock, configData: configData, quantized: false)
        let prompt = MLXArray(LatentMLA.prompt(6))[.newAxis]
        let tok = MLXArray([Int32(5)])[.newAxis]

        let cacheA = try fast.newCache(parameters: nil)
        _ = fast(prompt, cache: cacheA)
        let before = fast(tok, cache: cacheA).asType(.float32)
        eval(before)

        let origWeight = fast.model.layers[0].selfAttn.qProj!.weight
        let bumped = origWeight + MLXArray(Float(0.25), dtype: origWeight.dtype)
        try fast.update(parameters: ModuleParameters.unflattened([("model.layers.0.self_attn.q_proj.weight", bumped)]), verify: .noUnusedKeys)

        let cacheB = try fast.newCache(parameters: nil)
        _ = fast(prompt, cache: cacheB)
        let after = fast(tok, cache: cacheB).asType(.float32)
        eval(after)
        let diff = abs(after - before).max().item(Float.self)
        #expect(diff > 1e-3, "expected logits to reflect updated q_proj weight, diff=\(diff)")
    }
}

@Suite("Track T3 FLUNG Metal decode boost parity (#1307, #228)", .serialized)
struct FLUNGBoostTests {
    @Test("FLUNG precomputed modulation schedule matches live mod1/mod2 and invalidates on weight update (DJ-13)")
    func flungPrecomputedModulationParityAndInvalidation() throws {
        let model = try FLUNGModelTests.makeTinyModel(seed: 1307, json: FLUNGModelTests.tinyUpstreamConfigJSON)
        let states = withRandomState(MLXRandom.RandomState(seed: 42)) {
            MLXRandom.normal([1, 4, model.configuration.inputDim]).asType(.float32)
        }
        let prompt = MLXArray([Int32(1), 2, 3, 4])[.newAxis]
        let liveCache = try model.newFlowCache()
        model.prefillAlignedPrefix(tokens: prompt, cache: liveCache, positionOffset: 0)
        let ts = FLUNGFlowTokenIterator.descentGrid(
            steps: model.configuration.flowSteps, tMin: model.configuration.samplingProfile.tMin)
        let tStart = ts[1]
        let tNext = ts[2]
        let a = min(Float(1), max(Float(0), Float(1) - model.configuration.samplingProfile.sdeGamma * max(Float(0), tStart - tNext)))
        let effT = Float(1) - a * (Float(1) - tStart)
        let liveOut = model.predictBlockFlow(
            states: states, timestep: effT, tRef: tNext, selfCond: states, cache: liveCache, positionOffset: 4)
        eval(liveOut.logits)

        model.prepareFlowSchedule(dtype: .float32)
        let cachedCache = try model.newFlowCache()
        model.prefillAlignedPrefix(tokens: prompt, cache: cachedCache, positionOffset: 0)
        let fastOut = model.predictBlockFlow(
            states: states, timestep: effT, tRef: tNext, selfCond: states, cache: cachedCache, positionOffset: 4)
        eval(fastOut.logits)

        let gap = abs(fastOut.logits - liveOut.logits).max().item(Float.self)
        #expect(gap < 1e-4, "precomputed modulation drift \(gap)")
        #expect(argMax(fastOut.logits, axis: -1).asArray(Int32.self) == argMax(liveOut.logits, axis: -1).asArray(Int32.self))
        #expect(cachedCache.first?.offset == 4)

        let origMod = model.blocks[0].mod1.lin.weight
        let bumpedMod = origMod + MLXArray(Float(0.25), dtype: origMod.dtype)
        try model.update(parameters: ModuleParameters.unflattened([("blocks.0.mod1.lin.weight", bumpedMod)]), verify: .noUnusedKeys)
        let mutatedOut = model.predictBlockFlow(
            states: states, timestep: effT, tRef: tNext, selfCond: states, cache: cachedCache, positionOffset: 4)
        eval(mutatedOut.logits)
        #expect(abs(mutatedOut.logits - fastOut.logits).max().item(Float.self) > 1e-3)
    }

    @Test("FLUNG zero-copy KVCacheSimple read-only prefix preserves prefix state across steps")
    func flungZeroCopyPrefixKVCacheParity() throws {
        let model = try FLUNGModelTests.makeTinyModel(seed: 1308, json: FLUNGModelTests.tinyUpstreamConfigJSON)
        let prompt = MLXArray([Int32(4), 9, 12, 17, 23, 31])[.newAxis]
        let cache = try model.newFlowCache()
        model.prefillAlignedPrefix(tokens: prompt, cache: cache, positionOffset: 0)
        let savedPrefix = cache.map { $0.state.map { $0 + MLXArray(Float(0), dtype: $0.dtype) } }
        eval(savedPrefix.flatMap { $0 })

        let statesA = withRandomState(MLXRandom.RandomState(seed: 7)) {
            MLXRandom.normal([1, 4, model.configuration.inputDim]).asType(.float32)
        }
        let statesB = withRandomState(MLXRandom.RandomState(seed: 8)) {
            MLXRandom.normal([1, 4, model.configuration.inputDim]).asType(.float32)
        }
        let outA = model.predictBlockFlow(states: statesA, timestep: 0.5, tRef: 0.4, selfCond: statesA, cache: cache, positionOffset: 6)
        eval(outA.logits)
        let outB = model.predictBlockFlow(states: statesB, timestep: 0.4, tRef: 0.3, selfCond: statesB, cache: cache, positionOffset: 6)
        eval(outB.logits)

        #expect(cache.allSatisfy { $0.offset == 6 })
        for (layerIdx, layerCache) in cache.enumerated() {
            for (tensorIdx, tensor) in layerCache.state.enumerated() {
                let diff = abs(tensor - savedPrefix[layerIdx][tensorIdx]).max().item(Float.self)
                #expect(diff == 0, "prefix KV layer \(layerIdx) tensor \(tensorIdx) mutated: \(diff)")
            }
        }
    }

    @Test("FLUNGTopPKernel matches exact full-vocab topPMaskedProbabilities, argmax, top1Prob, and expectedState (#228)",
          arguments: [(512, DType.float32), (512, DType.bfloat16)])
    func flungTopPKernelParity(spec: (Int, DType)) throws {
        let (vocab, dtype) = spec
        let bigVocabJSON = FLUNGModelTests.tinyUpstreamConfigJSON.replacingOccurrences(
            of: "\"vocab_size\": 256", with: "\"vocab_size\": \(vocab)")
        let model = try FLUNGModelTests.makeTinyModel(seed: 1309, json: bigVocabJSON)
        let logits = withRandomState(MLXRandom.RandomState(seed: 99)) {
            (MLXRandom.normal([1, 6, vocab]) * 2.5).asType(dtype)
        }
        #expect(FLUNGTopPKernel.canUse(logits: logits))
        let top = FLUNGTopPKernel.run(logits: logits, temperature: 0.3, topP: 0.9)
        let gathered = model.cleanStateFromIds(top.topIndices)
        let kernelExpected = sum(
            top.topWeights.asType(gathered.dtype).expandedDimensions(axis: -1) * gathered,
            axis: -2
        ).asType(.float32)

        let table = try #require(model.normalizedEmbeddingTable())
        let fullProbs = FLUNGFlowTokenIterator.topPMaskedProbabilities(logits, temperature: 0.3, topP: 0.9)
        let fullExpected = matmul(fullProbs.asType(table.dtype), table).asType(.float32)
        let fullIds = argMax(logits, axis: -1)[0]
        let rawSoftmax = softmax(logits.asType(.float32) / Float(0.3), axis: -1)
        let fullTop1Prob = MLX.max(rawSoftmax, axis: -1)[0]
        eval(kernelExpected, top.argmaxIds, top.top1Probs, fullExpected, fullIds, fullTop1Prob)

        #expect(top.argmaxIds.asArray(UInt32.self).map(Int32.init) == fullIds.asArray(Int32.self))
        let probGap = abs(top.top1Probs - fullTop1Prob).max().item(Float.self)
        #expect(probGap < 1e-4, "top1Prob drift \(probGap)")
        let stateGap = abs(kernelExpected - fullExpected).max().item(Float.self)
        #expect(stateGap < 1e-3, "expectedState drift \(stateGap)")

        let stops: Set<Int> = [255]
        #expect(FLUNGFlowTokenIterator.effectiveObservedPrefix([10, 20, 255, 77, 88], stopTokenIds: stops, stepIndex: 1) == [10, 20, 255])
        #expect(FLUNGFlowTokenIterator.effectiveObservedPrefix([255, 1, 2], stopTokenIds: stops, stepIndex: 2) == [255, 1, 2])
        #expect(FLUNGFlowTokenIterator.effectiveObservedPrefix([255, 1, 2], stopTokenIds: stops, stepIndex: 4) == [255])
        #expect(FLUNGFlowTokenIterator.convergedPrefixLength(ids: [1, 2, 3, 4], probs: [0.99, 0.97, 0.80, 0.99], posStable: [2, 3, 2, 2]) == 2)
    }
}

@Suite("FLUNG Top-P 64 Early-Exit, Partial Overflow & Quantized Expected State Parity (#228)", .serialized)
struct FLUNGOverflowAndKernelTests {
    private static func makeVocab512Model(
        seed: UInt64, quantizeBits: Int? = nil, groupSize: Int = 64, bfloat16: Bool = false
    ) throws -> FLUNGModel {
        let json = FLUNGModelTests.tinyUpstreamConfigJSON.replacingOccurrences(
            of: "\"vocab_size\": 256", with: "\"vocab_size\": 512")
        let model = try FLUNGModelTests.makeTinyModel(seed: seed, json: json)
        if bfloat16 {
            model.update(parameters: model.parameters().mapValues { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 })
        }
        if let bits = quantizeBits {
            quantize(model: model, groupSize: groupSize, bits: bits, mode: .affine)
        }
        eval(model)
        return model
    }

    private static func referenceExpectedState(model: FLUNGModel, logits: MLXArray, temperature: Float, topP: Float) throws -> MLXArray {
        let table = try #require(model.normalizedEmbeddingTable())
        let fullProbs = FLUNGFlowTokenIterator.topPMaskedProbabilities(logits, temperature: temperature, topP: topP)
        return matmul(fullProbs.asType(table.dtype), table).asType(.float32)
    }

    @Test("FLUNGTopPKernel topK=64 covers 45-token spread, early-exits peaked rows, and preserves ties across shapes and dtypes (#228)",
          arguments: [(1, DType.float32), (3, DType.bfloat16), (7, DType.float32)])
    func topPKernel64EarlyExitAndTieParity(spec: (Int, DType)) throws {
        let (rows, dtype) = spec
        let vocab = 512
        let model = try Self.makeVocab512Model(seed: 2801)
        var host = [Float](repeating: -20.0, count: rows * vocab)
        for row in 0 ..< rows {
            let base = row * vocab
            switch row % 3 {
            case 0:
                host[base + (row * 19 + 5) % vocab] = 12.0
                host[base + (row * 19 + 6) % vocab] = 4.0
            case 1:
                for k in 0 ..< 45 {
                    host[base + ((k * 7 + row) % vocab)] = 6.0 - Float(k) * 0.01
                }
            default:
                host[base + 10] = 10.0
                host[base + 20] = 7.35
                host[base + 30] = 7.35
                host[base + 40] = 6.5
            }
        }
        let logits = MLXArray(host, [1, rows, vocab]).asType(dtype)
        #expect(FLUNGTopPKernel.topK == 64)
        #expect(FLUNGTopPKernel.canUse(logits: logits))
        let top = FLUNGTopPKernel.run(logits: logits, temperature: 1.0, topP: 0.9)
        let gathered = model.cleanStateFromIds(top.topIndices)
        let kernelX0 = sum(
            top.topWeights.asType(gathered.dtype).expandedDimensions(axis: -1) * gathered,
            axis: -2
        ).asType(.float32)
        let refX0 = try Self.referenceExpectedState(model: model, logits: logits, temperature: 1.0, topP: 0.9)
        let fullIds = argMax(logits, axis: -1)[0]
        let fullTop1 = MLX.max(softmax(logits.asType(.float32), axis: -1), axis: -1)[0]
        eval(top.overflow, top.argmaxIds, top.top1Probs, kernelX0, refX0, fullIds, fullTop1)

        #expect(top.overflow.asArray(UInt32.self) == [UInt32](repeating: 0, count: rows))
        #expect(top.argmaxIds.asArray(UInt32.self).map(Int32.init) == fullIds.asArray(Int32.self))
        #expect(abs(top.top1Probs - fullTop1).max().item(Float.self) < 1e-4)
        #expect(abs(kernelX0 - refX0).max().item(Float.self) < 1e-3)
    }

    @Test("Partial-row overflow merge and quantized expectedStateFromProbabilities match dense reference and invalidate on weight update (#228, DJ-13)",
          arguments: [(nil as Int?, 64, false), (6, 64, false), (6, 64, true), (4, 32, false)])
    func partialOverflowAndQuantizedExpectedStateParity(spec: (Int?, Int, Bool)) throws {
        let (bits, groupSize, bf16) = spec
        let vocab = 512
        let rows = 5
        let model = try Self.makeVocab512Model(seed: 2802, quantizeBits: bits, groupSize: groupSize, bfloat16: bf16)
        var host = [Float](repeating: -20.0, count: rows * vocab)
        for row in 0 ..< rows {
            let base = row * vocab
            if row == 1 || row == 3 {
                for j in 0 ..< 160 { host[base + j] = 5.0 }
            } else {
                host[base + row * 13 + 2] = 11.0
                host[base + row * 13 + 3] = 9.0
            }
        }
        let logits = MLXArray(host, [1, rows, vocab]).asType(.float32)
        let top = FLUNGTopPKernel.run(logits: logits, temperature: 1.0, topP: 0.9)
        let gathered = model.cleanStateFromIds(top.topIndices)
        let baseX0 = sum(
            top.topWeights.asType(gathered.dtype).expandedDimensions(axis: -1) * gathered,
            axis: -2
        ).asType(.float32)
        eval(top.overflow, baseX0)
        let flags = top.overflow.asArray(UInt32.self)
        #expect(flags == [0, 1, 0, 1, 0])

        let merged = try #require(
            FLUNGFlowTokenIterator.mergeOverflowExpectedState(
                model: model, logits: logits, baseX0: baseX0,
                overflowFlags: flags, temperature: 1.0, topP: 0.9))
        let fullProbs = FLUNGFlowTokenIterator.topPMaskedProbabilities(logits, temperature: 1.0, topP: 0.9)
        let fromProbs = FLUNGFlowTokenIterator.topPMaskedProbabilities(
            fromProbs: softmax(logits.asType(.float32), axis: -1), topP: 0.9)
        let directQuant = model.expectedStateFromProbabilities(fullProbs)
        let refX0 = try Self.referenceExpectedState(model: model, logits: logits, temperature: 1.0, topP: 0.9)
        eval(merged, directQuant, refX0, fullProbs, fromProbs)

        let tol: Float = bf16 ? 5e-3 : 1e-3
        #expect(abs(fullProbs - fromProbs).max().item(Float.self) == 0)
        #expect(abs(merged - refX0).max().item(Float.self) < tol)
        #expect(abs(directQuant - refX0).max().item(Float.self) < tol)

        if bits == nil, let origWeight = model.embedTable?.weight {
            let bumped = origWeight * MLXArray(Float(-1.0), dtype: origWeight.dtype) + MLXArray(Float(0.25), dtype: origWeight.dtype)
            try model.update(parameters: ModuleParameters.unflattened([("embed_table.weight", bumped)]), verify: .noUnusedKeys)
            let updated = model.expectedStateFromProbabilities(fullProbs)
            let updatedRef = try Self.referenceExpectedState(model: model, logits: logits, temperature: 1.0, topP: 0.9)
            eval(updated, updatedRef)
            #expect(abs(updated - directQuant).max().item(Float.self) > 1e-2)
            #expect(abs(updated - updatedRef).max().item(Float.self) < 1e-3)
        }
    }
}

extension FLUNGOverflowAndKernelTests {
    @Test("FLUNGTopPKernel uses invalid sentinel for empty slots and tracks exact eligible count at 61, 64, and 65 candidates")
    func topPKernelExactEligibleCountsAndEvictedGuard() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let vocab = 128
        for (eligible, expectOverflow) in [(61, UInt32(0)), (64, UInt32(0)), (65, UInt32(1))] {
            var host = [Float](repeating: -100.0, count: vocab)
            for j in 0 ..< eligible { host[j] = 0.0 }
            let logits = MLXArray(host, [1, 1, vocab])
            let out = FLUNGTopPKernel.run(logits: logits, temperature: 1.0, topP: 1.0)
            eval(out.overflow, out.topWeights)
            #expect(out.overflow.asArray(UInt32.self) == [expectOverflow], "eligible=\(eligible)")
            if expectOverflow == 0 {
                let sumW = out.topWeights.sum().item(Float.self)
                #expect(abs(sumW - 1.0) < 1e-4, "eligible=\(eligible) sumW=\(sumW)")
            }
        }
        var evictHost = [Float](repeating: -100.0, count: 1280)
        for k in 0 ..< 5 { evictHost[k * 256] = 1.0 }
        let evictOut = FLUNGTopPKernel.run(logits: MLXArray(evictHost, [1, 1, 1280]), temperature: 1.0, topP: 0.5)
        eval(evictOut.overflow)
        #expect(evictOut.overflow.asArray(UInt32.self) == [1])
    }

    @Test("Chunked globalScale expectedStateFromProbabilities matches dense reference over >4096 rows including 1-row tail chunk for scalar and per-row NVFP4 globalScale")
    func chunkedGlobalScaleProjectionParityOver4096Rows() throws {
        let vocab = 4097
        let json = FLUNGModelTests.tinyUpstreamConfigJSON.replacingOccurrences(
            of: "\"vocab_size\": 256", with: "\"vocab_size\": \(vocab)")
        for perRow in [false, true] {
            let model = try FLUNGModelTests.makeTinyModel(seed: perRow ? 2809 : 2808, json: json)
            let baseEmb = try #require(model.embedTable)
            let w = baseEmb.weight.asType(.float32)
            let (qw, scales, biases) = MLX.quantized(w, groupSize: 16, bits: 4, mode: .nvfp4)
            let gs = perRow
                ? MLXArray((0 ..< vocab).map { Float(0.75 + Double($0 % 17) * 0.03) }, [vocab, 1])
                : MLXArray(Float(1.35))
            let qEmb = QuantizedEmbedding(
                weight: qw, scales: scales, biases: biases,
                groupSize: 16, bits: 4, mode: .nvfp4, globalScale: gs
            )
            model.update(modules: ModuleChildren.unflattened([("embed_table", qEmb)]))
            model.invalidateCompiledTraces()

            let probs = softmax(MLXRandom.normal([1, 2, vocab], key: MLXRandom.key(77)), axis: -1)
            let chunked1 = model.expectedStateFromProbabilities(probs)
            let chunked2 = model.expectedStateFromProbabilities(probs)
            let denseRows = TokenRowSurgery.dequantizedRows(of: qEmb)
            let norm = maximum(sqrt(sum(denseRows * denseRows, axis: -1, keepDims: true)), MLXArray(Float(1e-12)))
            let ref = matmul(probs.asType(.float32), denseRows * (MLXArray(model.configuration.embedScale) / norm)).asType(.float32)
            eval(chunked1, chunked2, ref)
            #expect(abs(chunked1 - ref).max().item(Float.self) < 1e-4, "perRow=\(perRow)")
            #expect(abs(chunked2 - ref).max().item(Float.self) < 1e-4, "perRow=\(perRow)")
        }
    }
}
