import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum ClusteredMetalTestFixture {
    static func matrix(rows: Int, cols: Int, seed: UInt64, dtype: DType) -> MLXArray {
        var rng = SplitMix64(seed: seed)
        var values: [Float] = []
        values.reserveCapacity(rows * cols)
        let scale = 1.0 / Float(max(1, cols)).squareRoot()
        for _ in 0 ..< (rows * cols) {
            let u = Float(rng.next() >> 40) / Float(1 << 24) - 0.5
            values.append(u * 2.0 * scale)
        }
        let arr = MLXArray(values, [rows, cols])
        return dtype == .float32 ? arr : arr.asType(dtype)
    }

    static func query(cols: Int, seed: UInt64, dtype: DType) -> MLXArray {
        matrix(rows: 1, cols: cols, seed: seed, dtype: dtype)
    }

    static func tokenList(count: Int, vocab: Int, seed: UInt64, includePadding: Bool = true) -> MLXArray {
        var rng = SplitMix64(seed: seed)
        var ids: [Int32] = []
        ids.reserveCapacity(count)
        for index in 0 ..< count {
            if includePadding, count > 1, index % 5 == 2 {
                ids.append(-1)
            } else {
                ids.append(Int32(rng.next() % UInt64(vocab)))
            }
        }
        return MLXArray(ids)
    }

    static func assertParity(
        fused: MLXArray,
        reference: MLXArray,
        tokens: MLXArray,
        tolerance: Float
    ) {
        eval(fused, reference, tokens)
        let fusedVals = fused.asType(.float32).asArray(Float.self)
        let refVals = reference.asType(.float32).asArray(Float.self)
        let ids = tokens.asArray(Int32.self)
        #expect(fusedVals.count == ids.count)
        #expect(refVals.count == ids.count)
        var maxDiff: Float = 0
        for index in ids.indices {
            if ids[index] < 0 {
                #expect(fusedVals[index] == -Float.infinity)
                #expect(refVals[index] == -Float.infinity)
                #expect(!fusedVals[index].isNaN)
            } else {
                #expect(fusedVals[index].isFinite)
                maxDiff = max(maxDiff, abs(fusedVals[index] - refVals[index]))
            }
        }
        #expect(maxDiff <= tolerance, "maxAbsDiff=\(maxDiff) exceeded tolerance=\(tolerance)")
        if ids.contains(where: { $0 >= 0 }) {
            let fusedBest = ids[Int(fused.argMax().item(UInt32.self))]
            let refBest = ids[Int(reference.argMax().item(UInt32.self))]
            #expect(fusedBest == refBest)
        }
    }
}

@Suite("ClusteredOutputHead fused Metal indexed GEMV parity, DJ-12/R1/R5 safety, and zero-churn drafter (#1075, #937, #228)", .serialized)
struct ClusteredOutputHeadMetalTests {
    @Test("Quantized 4-bit affine indexed GEMV matches stock weight.gathered.logits across groupSize 32/64/128 and dtypes", arguments: [32, 64, 128], [DType.float16, .bfloat16, .float32])
    func affine4BitParityAcrossGroupSizesAndDTypes(groupSize: Int, dtype: DType) throws {
        ClusteredOutputHeadMetal.resetKernelStatus()
        let vocab = 256
        let dim = max(128, groupSize * 2)
        let rows = ClusteredMetalTestFixture.matrix(rows: vocab, cols: dim, seed: UInt64(100 + groupSize), dtype: dtype)
        let linear = QuantizedLinear(weight: rows, bias: nil, groupSize: groupSize, bits: 4, mode: .affine)
        let weight = try #require(ClusteredHeadWeight(head: linear, embedding: nil))
        let x = ClusteredMetalTestFixture.query(cols: dim, seed: UInt64(200 + groupSize), dtype: dtype)
        let tokens = ClusteredMetalTestFixture.tokenList(count: 65, vocab: vocab, seed: 301)

        let before = ClusteredOutputHeadMetal.nativeKernelStatus()
        let (fused, path) = ClusteredOutputHeadMetal.indexedLogitsWithPath(weight: weight, hidden: x, tokens: tokens, outputDType: dtype)
        let stock = ClusteredOutputHeadMetal.stockIndexedLogits(weight: weight, hidden: x, tokens: tokens, outputDType: dtype)
        let tol: Float = dtype == .float32 ? 1e-4 : 1e-2
        ClusteredMetalTestFixture.assertParity(fused: fused, reference: stock, tokens: tokens, tolerance: tol)

        let status = ClusteredOutputHeadMetal.nativeKernelStatus()
        #expect(status.isActive == (Device.defaultDevice() == .gpu))
        if Device.defaultDevice() == .gpu {
            #expect(path == .quantizedMetal)
            #expect(status.quantizedMetalHits > before.quantizedMetalHits)
        }
    }

    @Test("Quantized 8-bit affine indexed GEMV matches stock weight.gathered.logits across FP16, BF16, and FP32", arguments: [DType.float16, .bfloat16, .float32])
    func affine8BitParityAcrossDTypes(dtype: DType) throws {
        ClusteredOutputHeadMetal.resetKernelStatus()
        let vocab = 192
        let dim = 192
        let rows = ClusteredMetalTestFixture.matrix(rows: vocab, cols: dim, seed: 404, dtype: dtype)
        let linear = QuantizedLinear(weight: rows, bias: nil, groupSize: 64, bits: 8, mode: .affine)
        let weight = try #require(ClusteredHeadWeight(head: linear, embedding: nil))
        let x = ClusteredMetalTestFixture.query(cols: dim, seed: 405, dtype: dtype)
        let tokens = ClusteredMetalTestFixture.tokenList(count: 33, vocab: vocab, seed: 406)

        let before = ClusteredOutputHeadMetal.nativeKernelStatus()
        let (fused, path) = ClusteredOutputHeadMetal.indexedLogitsWithPath(weight: weight, hidden: x, tokens: tokens, outputDType: .float32)
        let stock = ClusteredOutputHeadMetal.stockIndexedLogits(weight: weight, hidden: x, tokens: tokens, outputDType: .float32)
        let tol: Float = dtype == .float32 ? 1e-4 : 1e-2
        ClusteredMetalTestFixture.assertParity(fused: fused, reference: stock, tokens: tokens, tolerance: tol)

        if Device.defaultDevice() == .gpu {
            #expect(path == .quantizedMetal)
            #expect(ClusteredOutputHeadMetal.nativeKernelStatus().quantizedMetalHits > before.quantizedMetalHits)
        }
    }

    @Test("Dense FP16, BF16, and FP32 indexed GEMV matches stock weight.gathered.logits with exact argMax", arguments: [DType.float16, .bfloat16, .float32])
    func denseIndexedGemvParityAcrossDTypes(dtype: DType) {
        ClusteredOutputHeadMetal.resetKernelStatus()
        let vocab = 192
        let dim = 192
        let rows = ClusteredMetalTestFixture.matrix(rows: vocab, cols: dim, seed: 505, dtype: dtype)
        let weight = ClusteredHeadWeight(dense: rows)
        let x = ClusteredMetalTestFixture.query(cols: dim, seed: 506, dtype: dtype)
        let tokens = ClusteredMetalTestFixture.tokenList(count: 65, vocab: vocab, seed: 507)

        let before = ClusteredOutputHeadMetal.nativeKernelStatus()
        let (fused, path) = ClusteredOutputHeadMetal.indexedLogitsWithPath(weight: weight, hidden: x, tokens: tokens, outputDType: dtype)
        let stock = ClusteredOutputHeadMetal.stockIndexedLogits(weight: weight, hidden: x, tokens: tokens, outputDType: dtype)
        let tol: Float = dtype == .float32 ? 1e-4 : 1e-2
        ClusteredMetalTestFixture.assertParity(fused: fused, reference: stock, tokens: tokens, tolerance: tol)

        if Device.defaultDevice() == .gpu {
            #expect(path == .denseMetal)
            #expect(ClusteredOutputHeadMetal.nativeKernelStatus().denseMetalHits > before.denseMetalHits)
        }
    }

    @Test("DJ-12 small buffers (< 8 elems) and R1 odd/non-tile shapes match stock without OOB or constant-address-space faults", arguments: [64, 96, 128, 192], [1, 3, 7, 17, 33, 65])
    func smallBuffersAndOddTileShapesParity(dim: Int, tokenCount: Int) throws {
        let vocab = 128
        let rows = ClusteredMetalTestFixture.matrix(rows: vocab, cols: dim, seed: UInt64(600 + dim + tokenCount), dtype: .float32)
        let qLinear = QuantizedLinear(weight: rows, bias: nil, groupSize: 32, bits: 4, mode: .affine)
        let qWeight = try #require(ClusteredHeadWeight(head: qLinear, embedding: nil))
        let dWeight = ClusteredHeadWeight(dense: rows)
        let x = ClusteredMetalTestFixture.query(cols: dim, seed: UInt64(700 + dim), dtype: .float32)
        let tokens = ClusteredMetalTestFixture.tokenList(count: tokenCount, vocab: vocab, seed: UInt64(800 + tokenCount))

        let qFused = ClusteredOutputHeadMetal.indexedLogits(weight: qWeight, hidden: x, tokens: tokens, outputDType: .float32)
        let qStock = ClusteredOutputHeadMetal.stockIndexedLogits(weight: qWeight, hidden: x, tokens: tokens, outputDType: .float32)
        ClusteredMetalTestFixture.assertParity(fused: qFused, reference: qStock, tokens: tokens, tolerance: 1e-4)

        let dFused = ClusteredOutputHeadMetal.indexedLogits(weight: dWeight, hidden: x, tokens: tokens, outputDType: .float32)
        let dStock = ClusteredOutputHeadMetal.stockIndexedLogits(weight: dWeight, hidden: x, tokens: tokens, outputDType: .float32)
        ClusteredMetalTestFixture.assertParity(fused: dFused, reference: dStock, tokens: tokens, tolerance: 1e-4)
    }

    @Test("Negative padding token IDs emit exact -infinity with zero NaN/OOB even when all tokens are -1")
    func negativePaddingTokenIDsEmitExactNegInfinity() throws {
        let rows = ClusteredMetalTestFixture.matrix(rows: 32, cols: 64, seed: 901, dtype: .float16)
        let qLinear = QuantizedLinear(weight: rows, bias: nil, groupSize: 32, bits: 4, mode: .affine)
        let qWeight = try #require(ClusteredHeadWeight(head: qLinear, embedding: nil))
        let dWeight = ClusteredHeadWeight(dense: rows)
        let x = ClusteredMetalTestFixture.query(cols: 64, seed: 902, dtype: .float16)
        let allNeg = MLXArray([Int32(-1), -1, -1])
        let mixed = MLXArray([Int32(-1), 0, -1, 31, -5, 7, -1])

        for tokens in [allNeg, mixed] {
            let qOut = ClusteredOutputHeadMetal.indexedLogits(weight: qWeight, hidden: x, tokens: tokens, outputDType: .float32)
            let qRef = ClusteredOutputHeadMetal.stockIndexedLogits(weight: qWeight, hidden: x, tokens: tokens, outputDType: .float32)
            ClusteredMetalTestFixture.assertParity(fused: qOut, reference: qRef, tokens: tokens, tolerance: 1e-2)

            let dOut = ClusteredOutputHeadMetal.indexedLogits(weight: dWeight, hidden: x, tokens: tokens, outputDType: .float16)
            let dRef = ClusteredOutputHeadMetal.stockIndexedLogits(weight: dWeight, hidden: x, tokens: tokens, outputDType: .float16)
            ClusteredMetalTestFixture.assertParity(fused: dOut, reference: dRef, tokens: tokens, tolerance: 1e-2)
        }
    }
}

extension ClusteredOutputHeadMetalTests {
    @Test("Fused scalar globalScale in affine quantized kernel matches stock, while per-row globalScale falls back cleanly")
    func scalarAndPerRowGlobalScaleParity() throws {
        let vocab = 64
        let dim = 64
        let rows = ClusteredMetalTestFixture.matrix(rows: vocab, cols: dim, seed: 950, dtype: .float32)
        let qLinear = QuantizedLinear(weight: rows, bias: nil, groupSize: 32, bits: 4, mode: .affine)
        let x = ClusteredMetalTestFixture.query(cols: dim, seed: 951, dtype: .float32)
        let tokens = ClusteredMetalTestFixture.tokenList(count: 17, vocab: vocab, seed: 952)

        let beforeScalar = ClusteredOutputHeadMetal.nativeKernelStatus()
        let scalarWeight = ClusteredHeadWeight(
            weight: qLinear.weight, scales: qLinear.scales, biases: qLinear.biases,
            globalScale: MLXArray(Float(2.5)), directGlobalScale: true,
            layout: ClusteredHeadWeight.Layout(groupSize: 32, bits: 4, mode: .affine)
        )
        let (scalarFused, scalarPath) = ClusteredOutputHeadMetal.indexedLogitsWithPath(weight: scalarWeight, hidden: x, tokens: tokens, outputDType: .float32)
        let scalarStock = ClusteredOutputHeadMetal.stockIndexedLogits(weight: scalarWeight, hidden: x, tokens: tokens, outputDType: .float32)
        ClusteredMetalTestFixture.assertParity(fused: scalarFused, reference: scalarStock, tokens: tokens, tolerance: 1e-4)
        if Device.defaultDevice() == .gpu {
            #expect(scalarPath == .quantizedMetal)
            #expect(ClusteredOutputHeadMetal.nativeKernelStatus().quantizedMetalHits > beforeScalar.quantizedMetalHits)
        }

        let beforePerRow = ClusteredOutputHeadMetal.nativeKernelStatus()
        let perRowScale = MLXArray((0 ..< vocab).map { Float($0 + 1) * 0.1 }, [vocab])
        let perRowWeight = ClusteredHeadWeight(
            weight: qLinear.weight, scales: qLinear.scales, biases: qLinear.biases,
            globalScale: perRowScale, directGlobalScale: true,
            layout: ClusteredHeadWeight.Layout(groupSize: 32, bits: 4, mode: .affine)
        )
        let (perRowOut, perRowPath) = ClusteredOutputHeadMetal.indexedLogitsWithPath(weight: perRowWeight, hidden: x, tokens: tokens, outputDType: .float32)
        let perRowStock = ClusteredOutputHeadMetal.stockIndexedLogits(weight: perRowWeight, hidden: x, tokens: tokens, outputDType: .float32)
        ClusteredMetalTestFixture.assertParity(fused: perRowOut, reference: perRowStock, tokens: tokens, tolerance: 1e-4)
        if Device.defaultDevice() == .gpu {
            #expect(perRowPath == .fallback("per_row_global_scale"))
            #expect(ClusteredOutputHeadMetal.nativeKernelStatus().fallbackHits > beforePerRow.fallbackHits)
        }
    }

    @Test("CPU device fallback produces exact parity and reports gpuAvailable == false on nativeKernelStatus()")
    func cpuDeviceFallbackParityAndStatus() throws {
        let vocab = 64
        let dim = 64
        let rows = ClusteredMetalTestFixture.matrix(rows: vocab, cols: dim, seed: 1001, dtype: .float32)
        let qLinear = QuantizedLinear(weight: rows, bias: nil, groupSize: 32, bits: 4, mode: .affine)
        let qWeight = try #require(ClusteredHeadWeight(head: qLinear, embedding: nil))
        let x = ClusteredMetalTestFixture.query(cols: dim, seed: 1002, dtype: .float32)
        let tokens = ClusteredMetalTestFixture.tokenList(count: 17, vocab: vocab, seed: 1003)

        let gpuOut = ClusteredOutputHeadMetal.indexedLogits(weight: qWeight, hidden: x, tokens: tokens, outputDType: .float32)
        eval(gpuOut)

        let beforeCpu = ClusteredOutputHeadMetal.nativeKernelStatus()
        let (cpuOut, cpuPath, cpuStatus) = Device.withDefaultDevice(.cpu) {
            let (out, path) = ClusteredOutputHeadMetal.indexedLogitsWithPath(weight: qWeight, hidden: x, tokens: tokens, outputDType: .float32)
            eval(out)
            return (out, path, ClusteredOutputHeadMetal.nativeKernelStatus())
        }

        #expect(cpuStatus.gpuAvailable == false)
        #expect(cpuStatus.isActive == false)
        #expect(cpuPath == .fallback("cpu_device"))
        #expect(cpuStatus.fallbackHits > beforeCpu.fallbackHits)
        ClusteredMetalTestFixture.assertParity(fused: gpuOut, reference: cpuOut, tokens: tokens, tolerance: 1e-4)
    }

    @Test("Fused slot token expansion matches multi-slot ClusteredOutputHead candidates and nativeKernelStatus tracks active hits (#228)")
    func fusedSlotExpansionAndTinyModelParity() throws {
        ClusteredOutputHeadMetal.resetKernelStatus()
        let target = try TinyModel.make(.qwen35)
        quantize(model: target, groupSize: 64, bits: 4)
        eval(target)
        let resolved = try #require(ResolvedOutputHead.resolve(in: target as Module, isTargetHead: true))
        let weight = try #require(resolved.weight)
        let head = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 16, probes: 4, seed: 17))
        let hidden = ClusteredMetalTestFixture.query(cols: weight.dimensions, seed: 18, dtype: .float32)

        let (gpuTokens, gpuLogits) = head.candidates(hidden)
        eval(gpuTokens, gpuLogits)
        let gpuStatus = ClusteredOutputHeadMetal.nativeKernelStatus()

        let (cpuTokens, cpuLogits) = Device.withDefaultDevice(.cpu) {
            let result = head.candidates(hidden)
            eval(result.tokens, result.logits)
            return result
        }

        let gpuMap = Dictionary(
            uniqueKeysWithValues: zip(gpuTokens.asArray(Int32.self), gpuLogits.asArray(Float.self)).filter { $0.0 >= 0 }
        )
        let cpuMap = Dictionary(
            uniqueKeysWithValues: zip(cpuTokens.asArray(Int32.self), cpuLogits.asArray(Float.self)).filter { $0.0 >= 0 }
        )
        #expect(Set(gpuMap.keys) == Set(cpuMap.keys))
        for (tok, gpuVal) in gpuMap {
            let cpuVal = try #require(cpuMap[tok])
            #expect(abs(gpuVal - cpuVal) <= 1e-2)
        }
        #expect(head.argMax(hidden).item(Int32.self) == Device.withDefaultDevice(.cpu) { head.argMax(hidden).item(Int32.self) })
        if Device.defaultDevice() == .gpu {
            #expect(gpuStatus.isActive)
            #expect(gpuStatus.quantizedMetalHits >= 1)
            let registrySnapshot = NativeKernelStatusRegistry.shared.snapshot()
            let recorded = try #require(registrySnapshot.kernels.first { $0.name == "basalt_clustered_indexed_qgemv" })
            #expect(recorded.hitCount >= 1)
            #expect(recorded.uses64BitOffsets == true)
        }
    }

    @Test("Standalone Gemma 4 assistant drafter (isTargetHead == false) installs draft module persistently without per-step churn and restores on mutation")
    func standaloneAssistantZeroChurnInstallAndMutationGuard() throws {
        let target = try TinyModel.make(.gemma4Unified)
        let assistantConfig = try JSONDecoder.json5().decode(
            Gemma4AssistantConfiguration.self, from: Data(Gemma4AssistantMTPTests.drafterConfig.utf8))
        let assistant = withRandomState(MLXRandom.RandomState(seed: 1075)) { Gemma4AssistantDraftModel(assistantConfig) }
        eval(assistant)
        let resolved = try #require(ClusteredOutputHead.draftOutputHead(for: assistant, target: target))
        #expect(resolved.isTargetHead == false)
        let weight = try #require(resolved.weight)
        let head = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 16, probes: 2, seed: 21))
        let draft = resolved.makeDraftModule(head)

        #expect(resolved.liveModule() === resolved.originalModule)
        resolved.withDrafterModule(draft, target: target) {
            #expect(resolved.liveModule() === draft)
        }
        #expect(resolved.liveModule() === draft)
        #expect(ResolvedOutputHead.resolve(in: assistant)?.weight != nil)

        resolved.withDrafterModule(draft, target: target) {
            #expect(resolved.liveModule() === draft)
        }
        #expect(resolved.liveModule() === draft)

        let replacement = Embedding(embeddingCount: weight.rows, dimensions: weight.dimensions)
        eval(replacement)
        assistant.update(modules: ModuleChildren.unflattened([(resolved.path, replacement)]))
        assistant.invalidateCompiledTraces()
        var observedAfterSwap: Module?
        resolved.withDrafterModule(draft, target: target) {
            observedAfterSwap = resolved.liveModule()
        }
        #expect(observedAfterSwap === replacement)
        #expect(resolved.liveModule() === replacement)
    }
}

extension ClusteredOutputHeadMetalTests {
    @Test("Out-of-bounds token IDs (>= vocab and Int32.min) return -infinity on both Metal and stock paths")
    func outOfBoundsTokensMatchStockWithNegInfinity() throws {
        let vocab = 16
        let dim = 64
        let rows = ClusteredMetalTestFixture.matrix(rows: vocab, cols: dim, seed: 2001, dtype: .float32)
        let qLinear = QuantizedLinear(weight: rows, bias: nil, groupSize: 32, bits: 4, mode: .affine)
        let qWeight = try #require(ClusteredHeadWeight(head: qLinear, embedding: nil))
        let denseWeight = ClusteredHeadWeight(dense: rows)
        let x = ClusteredMetalTestFixture.query(cols: dim, seed: 2002, dtype: .float32)
        let tokens = MLXArray([Int32(0), Int32(-1), Int32(vocab), Int32(vocab + 100), Int32.min, Int32(vocab - 1)])

        let qFused = ClusteredOutputHeadMetal.indexedLogits(weight: qWeight, hidden: x, tokens: tokens, outputDType: .float32)
        let qStock = ClusteredOutputHeadMetal.stockIndexedLogits(weight: qWeight, hidden: x, tokens: tokens, outputDType: .float32)
        let dFused = ClusteredOutputHeadMetal.indexedLogits(weight: denseWeight, hidden: x, tokens: tokens, outputDType: .float32)
        let dStock = ClusteredOutputHeadMetal.stockIndexedLogits(weight: denseWeight, hidden: x, tokens: tokens, outputDType: .float32)
        eval(qFused, qStock, dFused, dStock)

        let qVals = qFused.asArray(Float.self)
        let qRef = qStock.asArray(Float.self)
        let dVals = dFused.asArray(Float.self)
        let dRef = dStock.asArray(Float.self)
        for idx in [1, 2, 3, 4] {
            #expect(qVals[idx] == -Float.infinity)
            #expect(qRef[idx] == -Float.infinity)
            #expect(dVals[idx] == -Float.infinity)
            #expect(dRef[idx] == -Float.infinity)
        }
        for idx in [0, 5] {
            #expect(abs(qVals[idx] - qRef[idx]) <= 1e-4)
            #expect(abs(dVals[idx] - dRef[idx]) <= 1e-4)
        }
    }

    @Test("Adversarial R1/R3/R4/R7: dense odd dims, <8-elem quantized weight, FP16 extremes, non-direct globalScale, and slot guard")
    func adversarialKernelRoundsR1R3R4R7AndSlotGuard() throws {
        for oddDim in [1, 3, 7, 17, 33, 65] {
            let rows = ClusteredMetalTestFixture.matrix(rows: 8, cols: oddDim, seed: UInt64(2100 + oddDim), dtype: .float32)
            let x = ClusteredMetalTestFixture.query(cols: oddDim, seed: UInt64(2200 + oddDim), dtype: .float32)
            let tokens = MLXArray([Int32(0), Int32(7), Int32(-1), Int32(3)])
            let denseWeight = ClusteredHeadWeight(dense: rows)
            let fused = ClusteredOutputHeadMetal.indexedLogits(weight: denseWeight, hidden: x, tokens: tokens, outputDType: .float32)
            let stock = ClusteredOutputHeadMetal.stockIndexedLogits(weight: denseWeight, hidden: x, tokens: tokens, outputDType: .float32)
            ClusteredMetalTestFixture.assertParity(fused: fused, reference: stock, tokens: tokens, tolerance: 1e-4)
        }

        let tinyRows = ClusteredMetalTestFixture.matrix(rows: 1, cols: 32, seed: 2301, dtype: .float32)
        let tinyQ = QuantizedLinear(weight: tinyRows, bias: nil, groupSize: 32, bits: 4, mode: .affine)
        let tinyWeight = try #require(ClusteredHeadWeight(head: tinyQ, embedding: nil))
        let tinyX = ClusteredMetalTestFixture.query(cols: 32, seed: 2302, dtype: .float32)
        let tinyTok = MLXArray([Int32(0)])
        let tinyFused = ClusteredOutputHeadMetal.indexedLogits(weight: tinyWeight, hidden: tinyX, tokens: tinyTok, outputDType: .float32)
        let tinyStock = ClusteredOutputHeadMetal.stockIndexedLogits(weight: tinyWeight, hidden: tinyX, tokens: tinyTok, outputDType: .float32)
        ClusteredMetalTestFixture.assertParity(fused: tinyFused, reference: tinyStock, tokens: tinyTok, tolerance: 1e-4)

        let nonDirect = ClusteredHeadWeight(
            weight: tinyQ.weight, scales: tinyQ.scales, biases: tinyQ.biases,
            globalScale: MLXArray(Float(1344.0)), directGlobalScale: false,
            layout: ClusteredHeadWeight.Layout(groupSize: 32, bits: 4, mode: .affine)
        )
        let ndFused = ClusteredOutputHeadMetal.indexedLogits(weight: nonDirect, hidden: tinyX, tokens: tinyTok, outputDType: .float32)
        let ndStock = ClusteredOutputHeadMetal.stockIndexedLogits(weight: nonDirect, hidden: tinyX, tokens: tinyTok, outputDType: .float32)
        ClusteredMetalTestFixture.assertParity(fused: ndFused, reference: ndStock, tokens: tinyTok, tolerance: 1e-4)

        let extremeRows = MLXArray([Float](repeating: 30_000, count: 32) + [Float](repeating: -30_000, count: 32), [2, 32]).asType(.float16)
        let extremeX = MLXArray([Float](repeating: 0.05, count: 32), [1, 32]).asType(.float16)
        let extremeTok = MLXArray([Int32(0), Int32(1)])
        let extFused = ClusteredOutputHeadMetal.indexedLogits(weight: ClusteredHeadWeight(dense: extremeRows), hidden: extremeX, tokens: extremeTok, outputDType: .float16)
        let extStock = ClusteredOutputHeadMetal.stockIndexedLogits(weight: ClusteredHeadWeight(dense: extremeRows), hidden: extremeX, tokens: extremeTok, outputDType: .float16)
        eval(extFused, extStock)
        #expect(extFused.asArray(Float.self).allSatisfy { $0.isFinite })
        ClusteredMetalTestFixture.assertParity(fused: extFused, reference: extStock, tokens: extremeTok, tolerance: 1e-1)

        let mismatched = ClusteredOutputHeadMetal.expandSlotTokens(
            topOrder: MLXArray([Int32(0), Int32(1)]),
            clusterFirstSlot: MLXArray([Int32(0), Int32(1), Int32(2)]),
            clusterSlots: MLXArray([Int32(1), Int32(1)]),
            slotTokens: MLXArray([Int32(0), Int32(1)], [2, 1]),
            probeCount: 2
        )
        #expect(mismatched == nil)
    }

    @Test("Vectorized dense GEMV (K=1024 and odd K) matches stock across BF16/FP16/FP32, and Gemma4Assistant direct argMax bypasses 262k scatter losslessly")
    func vectorizedDenseAndGemma4DirectArgMaxParity() throws {
        for dtype in [DType.bfloat16, .float16, .float32] {
            for dim in [17, 1024] {
                let rows = ClusteredMetalTestFixture.matrix(rows: 32, cols: dim, seed: UInt64(3100 + dim), dtype: dtype)
                let x = ClusteredMetalTestFixture.query(cols: dim, seed: UInt64(3200 + dim), dtype: dtype)
                let tokens = ClusteredMetalTestFixture.tokenList(count: 19, vocab: 32, seed: 3300)
                let weight = ClusteredHeadWeight(dense: rows)
                let (fused, path) = ClusteredOutputHeadMetal.indexedLogitsWithPath(weight: weight, hidden: x, tokens: tokens, outputDType: .float32)
                let stock = ClusteredOutputHeadMetal.stockIndexedLogits(weight: weight, hidden: x, tokens: tokens, outputDType: .float32)
                let tol: Float = dtype == .float32 ? 1e-4 : 2e-2
                ClusteredMetalTestFixture.assertParity(fused: fused, reference: stock, tokens: tokens, tolerance: tol)
                if Device.defaultDevice() == .gpu {
                    #expect(path == .denseMetal)
                }
            }
        }

        let target = try TinyModel.make(.gemma4Unified)
        let assistantConfig = try JSONDecoder.json5().decode(
            Gemma4AssistantConfiguration.self, from: Data(Gemma4AssistantMTPTests.drafterConfig.utf8))
        let assistant = withRandomState(MLXRandom.RandomState(seed: 3401)) { Gemma4AssistantDraftModel(assistantConfig) }
        eval(assistant)
        let greedyDrafter = GreedySharedKVDrafter(assistant)
        let resolved = try #require(ClusteredOutputHead.draftOutputHead(for: greedyDrafter, target: target))
        let weight = try #require(resolved.weight)
        let head = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 16, probes: 4, seed: 3402))
        let wrapped = try #require(ClusteredOutputHead.wrap(drafter: greedyDrafter, head: head, target: target) as? ClusteredHeadSharedKVDrafter)

        let promptTokens: [Int32] = [3, 12, 27, 8]
        let params = GenerateParameters(maxTokens: 10, temperature: 0)
        let plain = Array(IteratorSequence(try TokenIterator(input: LMInput(tokens: MLXArray(promptTokens)), model: target, parameters: params)))
        var iterator = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(promptTokens)),
            mainModel: target,
            drafter: wrapped,
            parameters: params,
            blockSize: 4
        )
        var actual: [Int] = []
        while let tok = iterator.next() { actual.append(tok) }
        #expect(actual == plain)
        #expect(iterator.proposedCount > 0)
        #expect(wrapped.directArgMaxTokenCount == iterator.proposedCount)
    }
}
