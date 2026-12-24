import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Fused LoRA delta kernel and FastServedLoRAContainer parity (#1664, #228)", .serialized, TrainingScratch())
struct FusedLoRADeltaKernelTests {
    @Test("FusedLoRADeltaKernel matches reference across ranks 4, 8, 16, 32, 64 and FP16, BF16, FP32 dtypes",
          arguments: [4, 8, 16, 32, 64])
    func kernelMatchesReferenceAcrossRanks(_ rank: Int) {
        withRandomState(MLXRandom.RandomState(seed: UInt64(100 + rank))) {
            for dtype in [DType.float16, .bfloat16, .float32] {
                let scale: Float = 1.0
                let scaleBuf = MLXArray([scale], [1])
                let x = (MLXRandom.normal([1, 1, 64], dtype: .float32) * Float(0.25)).asType(dtype)
                let a = (MLXRandom.normal([64, rank], dtype: .float32) * Float(0.1)).asType(dtype)
                let b = (MLXRandom.normal([rank, 128], dtype: .float32) * Float(0.1)).asType(dtype)
                let yBase = (MLXRandom.normal([1, 1, 128], dtype: .float32) * Float(0.25)).asType(dtype)
                let actual = FusedLoRADeltaKernel.apply(x: x, loraA: a, loraB: b, yBase: yBase, scaleBuffer: scaleBuf)
                let expected = FusedLoRADeltaKernel.fallback(x: x, loraA: a, loraB: b, yBase: yBase, scaleBuffer: scaleBuf)
                eval(actual, expected)
                #expect(actual.shape == expected.shape)
                #expect(actual.dtype == dtype)
                #expect(BatchProbe.maxAbs(actual.asType(.float32), expected.asType(.float32)) <= tolerance(for: dtype))
            }
        }
    }

    @Test("FusedLoRADeltaKernel handles batched decode, odd shapes, small constant buffers, non-contiguous inputs, and mixed dtypes")
    func kernelAdversarialEdgeCases() {
        withRandomState(MLXRandom.RandomState(seed: 2026)) {
            let cases: [(Int, Int, Int, Int)] = [(1, 1, 1, 1), (3, 7, 3, 17), (7, 33, 17, 65), (2, 129, 33, 257)]
            for (batch, inDim, rank, outDim) in cases {
                let scaleBuf = MLXArray([Float(1.5)], [1])
                let x = (MLXRandom.normal([batch, 1, inDim], dtype: .float32) * Float(0.2)).asType(.float16)
                let a = (MLXRandom.normal([inDim, rank], dtype: .float32) * Float(0.1)).asType(.float16)
                let b = (MLXRandom.normal([rank, outDim], dtype: .float32) * Float(0.1)).asType(.float16)
                let yBase = (MLXRandom.normal([batch, 1, outDim], dtype: .float32) * Float(0.2)).asType(.float16)
                let actual = FusedLoRADeltaKernel.apply(x: x, loraA: a, loraB: b, yBase: yBase, scaleBuffer: scaleBuf)
                let expected = FusedLoRADeltaKernel.fallback(x: x, loraA: a, loraB: b, yBase: yBase, scaleBuffer: scaleBuf)
                eval(actual, expected)
                #expect(BatchProbe.maxAbs(actual.asType(.float32), expected.asType(.float32)) <= 1e-3)
            }
            verifyNonContiguousMixedAndZero()
        }
    }

    @Test("FusedLoRADeltaKernel falls back cleanly for rank > 64, prefill T > 1, and useMetal = false")
    func kernelFallbackPaths() {
        withRandomState(MLXRandom.RandomState(seed: 77)) {
            let scaleBuf = MLXArray([Float(1.0)], [1])
            let xPrefill = (MLXRandom.normal([1, 5, 64], dtype: .float32) * Float(0.2)).asType(.float16)
            let a8 = (MLXRandom.normal([64, 8], dtype: .float32) * Float(0.1)).asType(.float16)
            let b8 = (MLXRandom.normal([8, 64], dtype: .float32) * Float(0.1)).asType(.float16)
            let yPrefill = (MLXRandom.normal([1, 5, 64], dtype: .float32) * Float(0.2)).asType(.float16)
            let actualPrefill = FusedLoRADeltaKernel.apply(x: xPrefill, loraA: a8, loraB: b8, yBase: yPrefill, scaleBuffer: scaleBuf)
            let expectedPrefill = FusedLoRADeltaKernel.fallback(x: xPrefill, loraA: a8, loraB: b8, yBase: yPrefill, scaleBuffer: scaleBuf)
            eval(actualPrefill, expectedPrefill)
            #expect(BatchProbe.maxAbs(actualPrefill.asType(.float32), expectedPrefill.asType(.float32)) == 0)

            let x2DPrefill = (MLXRandom.normal([FusedLoRADeltaKernel.maxDecodeBatch + 1, 64], dtype: .float32) * Float(0.2)).asType(.float16)
            let y2DPrefill = (MLXRandom.normal([FusedLoRADeltaKernel.maxDecodeBatch + 1, 64], dtype: .float32) * Float(0.2)).asType(.float16)
            let actual2DPrefill = FusedLoRADeltaKernel.apply(x: x2DPrefill, loraA: a8, loraB: b8, yBase: y2DPrefill, scaleBuffer: scaleBuf)
            let expected2DPrefill = FusedLoRADeltaKernel.fallback(x: x2DPrefill, loraA: a8, loraB: b8, yBase: y2DPrefill, scaleBuffer: scaleBuf)
            eval(actual2DPrefill, expected2DPrefill)
            #expect(BatchProbe.maxAbs(actual2DPrefill.asType(.float32), expected2DPrefill.asType(.float32)) == 0)

            let xDecode = xPrefill[0..., 0..<1, 0...]
            let yDecode = yPrefill[0..., 0..<1, 0...]
            let a80 = (MLXRandom.normal([64, 80], dtype: .float32) * Float(0.05)).asType(.float16)
            let b80 = (MLXRandom.normal([80, 64], dtype: .float32) * Float(0.05)).asType(.float16)
            let actualHighRank = FusedLoRADeltaKernel.apply(x: xDecode, loraA: a80, loraB: b80, yBase: yDecode, scaleBuffer: scaleBuf)
            let expectedHighRank = FusedLoRADeltaKernel.fallback(x: xDecode, loraA: a80, loraB: b80, yBase: yDecode, scaleBuffer: scaleBuf)
            eval(actualHighRank, expectedHighRank)
            #expect(BatchProbe.maxAbs(actualHighRank.asType(.float32), expectedHighRank.asType(.float32)) == 0)

            let actualCPU = FusedLoRADeltaKernel.apply(x: xDecode, loraA: a8, loraB: b8, yBase: yDecode, scaleBuffer: scaleBuf, useMetal: false)
            let expectedCPU = FusedLoRADeltaKernel.fallback(x: xDecode, loraA: a8, loraB: b8, yBase: yDecode, scaleBuffer: scaleBuf)
            eval(actualCPU, expectedCPU)
            #expect(BatchProbe.maxAbs(actualCPU.asType(.float32), expectedCPU.asType(.float32)) == 0)
        }
    }

    @Test("FastServedLoRALinear and FastServedQuantizedLoRALinear match stock LoRALinear and QLoRALinear layers",
          arguments: [DType.float16, .bfloat16])
    func layerParityAndToggle(_ dtype: DType) throws {
        try withRandomState(MLXRandom.RandomState(seed: 314)) {
            let dense = Linear(weight: (MLXRandom.normal([64, 64], dtype: .float32) * Float(0.05)).asType(dtype), bias: nil)
            let a = (MLXRandom.normal([64, 8], dtype: .float32) * Float(0.05)).asType(dtype)
            let b = (MLXRandom.normal([8, 64], dtype: .float32) * Float(0.05)).asType(dtype)
            try verifyDenseLayer(dense: dense, loraA: a, loraB: b, dtype: dtype)
            try verifyQuantizedLayer(dense: dense, loraA: a, loraB: b, dtype: dtype)
        }
    }

    @Test("TinyModel qwen3 LoRA parity, toggle, unused-key rollback, and load/unload/reload round-trip",
          arguments: [
            (false, DType.float16),
            (true, DType.float16),
            (true, DType.bfloat16),
          ])
    func tinyModelQwen3ParityAndRoundTrip(_ quantized: Bool, _ dtype: DType) throws {
        let model = try TinyModel.make(.qwen3)
        model.update(parameters: model.parameters().mapValues { $0.asType(dtype) })
        if quantized { MLXNN.quantize(model: model, groupSize: 64, bits: 4, mode: .affine) }
        model.invalidateCompiledTraces()
        try model.prepare()
        model.train(false)
        eval(model)

        let plain = try greedyTrace(model, steps: 6)
        let dir = try LabGateTests.adapterDirectory(rank: 8, storedRank: 8, seed: 55, dropout: 0.25)
        let stock = try LoRAContainer.from(directory: dir)
        try model.load(adapter: stock)
        model.train(false)
        let expected = try greedyTrace(model, steps: 6)
        model.unload(adapter: stock)
        model.train(false)

        let served = try MLXInferenceEngine.loadServedAdapter(
            at: dir, into: model, refused: MLXInferenceEngine.adapterRefusal("fast")
        )
        let fast = try #require(served as? FastServedLoRAContainer)
        verifyEligibility(stock: stock, in: model)
        let modelTol: Float = dtype == .bfloat16 ? 3e-2 : 5e-3
        try verifyRoundTrip(model: model, fast: fast, quantized: quantized, plain: plain, expected: expected, tol: modelTol)
        try verifyUnusedKeyRollback(model: model, stock: stock, plain: plain)
    }
}

extension FusedLoRADeltaKernelTests {
    private func verifyNonContiguousMixedAndZero() {
        let scaleBuf = MLXArray([Float(1.0)], [1])
        let rawX = (MLXRandom.normal([64, 3], dtype: .float32) * Float(0.2)).asType(.float16).transposed()
        let a = (MLXRandom.normal([64, 8], dtype: .float32) * Float(0.1)).asType(.float16)
        let b = (MLXRandom.normal([8, 48], dtype: .float32) * Float(0.1)).asType(.float16)
        let y2D = (MLXRandom.normal([3, 48], dtype: .float32) * Float(0.2)).asType(.float16)
        let actual2D = FusedLoRADeltaKernel.apply(x: rawX, loraA: a, loraB: b, yBase: y2D, scaleBuffer: scaleBuf)
        let expected2D = FusedLoRADeltaKernel.fallback(x: rawX, loraA: a, loraB: b, yBase: y2D, scaleBuffer: scaleBuf)
        eval(actual2D, expected2D)
        #expect(BatchProbe.maxAbs(actual2D.asType(.float32), expected2D.asType(.float32)) <= 1e-3)

        let actual1D = FusedLoRADeltaKernel.apply(x: rawX[0], loraA: a, loraB: b, yBase: y2D[0], scaleBuffer: scaleBuf)
        let expected1D = FusedLoRADeltaKernel.fallback(x: rawX[0], loraA: a, loraB: b, yBase: y2D[0], scaleBuffer: scaleBuf)
        eval(actual1D, expected1D)
        #expect(BatchProbe.maxAbs(actual1D.asType(.float32), expected1D.asType(.float32)) <= 1e-3)

        let xMix = (MLXRandom.normal([1, 1, 64], dtype: .float32) * Float(0.2)).asType(.bfloat16)
        let yMix = (MLXRandom.normal([1, 1, 48], dtype: .float32) * Float(0.2)).asType(.bfloat16)
        let bMix = b.asType(.bfloat16)
        let actualMix = FusedLoRADeltaKernel.apply(x: xMix, loraA: a, loraB: bMix, yBase: yMix, scaleBuffer: scaleBuf)
        let expectedMix = FusedLoRADeltaKernel.fallback(x: xMix, loraA: a, loraB: bMix, yBase: yMix, scaleBuffer: scaleBuf)
        eval(actualMix, expectedMix)
        #expect(actualMix.dtype == .bfloat16)
        #expect(BatchProbe.maxAbs(actualMix.asType(.float32), expectedMix.asType(.float32)) <= 1e-2)

        let yZeroBase = y2D[0..<1].reshaped(1, 1, 48)
        let zeroOut = FusedLoRADeltaKernel.apply(x: MLXArray.zeros([1, 1, 64], dtype: .float16), loraA: a, loraB: b, yBase: yZeroBase, scaleBuffer: scaleBuf)
        eval(zeroOut)
        #expect(BatchProbe.maxAbs(zeroOut.asType(.float32), yZeroBase.asType(.float32)) == 0)
    }

    private func verifyDenseLayer(dense: Linear, loraA: MLXArray, loraB: MLXArray, dtype: DType) throws {
        let scale: Float = 2.0
        let tol = tolerance(for: dtype)
        let stock = try #require(LoRALinear.from(linear: dense, rank: 8, scale: scale) as? LoRALinear)
        stock.update(parameters: ModuleParameters.unflattened(["lora_a": loraA, "lora_b": loraB]))
        stock.train(false)
        let fast = FastServedLoRALinear(linear: dense, loraA: loraA, loraB: loraB, scale: scale)
        fast.train(false)
        for seqLen in [1, 4] {
            let x = (MLXRandom.normal([1, seqLen, 64], dtype: .float32) * Float(0.2)).asType(dtype)
            let ref = stock(x)
            let act = fast(x)
            eval(ref, act)
            #expect(act.dtype == dtype)
            #expect(BatchProbe.maxAbs(act.asType(.float32), ref.asType(.float32)) <= tol)
        }
        let xOne = (MLXRandom.normal([1, 1, 64], dtype: .float32) * Float(0.2)).asType(dtype)
        let updatedB = loraB * Float(0.25)
        fast.update(parameters: ModuleParameters.unflattened(["lora_b": updatedB]))
        stock.update(parameters: ModuleParameters.unflattened(["lora_b": updatedB]))
        let refUpdated = stock(xOne)
        let actUpdated = fast(xOne)
        eval(refUpdated, actUpdated)
        #expect(BatchProbe.maxAbs(actUpdated.asType(.float32), refUpdated.asType(.float32)) <= tol)
        fast.loraEnabled = false
        let plain = dense(xOne)
        let off = fast(xOne)
        eval(plain, off)
        #expect(BatchProbe.maxAbs(off.asType(.float32), plain.asType(.float32)) == 0)
        let fusedStock = try #require(stock.fused() as? Linear)
        let fusedFast = try #require(fast.fused() as? Linear)
        eval(fusedStock.weight, fusedFast.weight)
        #expect(BatchProbe.maxAbs(fusedFast.weight.asType(.float32), fusedStock.weight.asType(.float32)) == 0)
    }

    private func verifyQuantizedLayer(dense: Linear, loraA: MLXArray, loraB: MLXArray, dtype: DType) throws {
        let scale: Float = 2.0
        let tol = tolerance(for: dtype)
        let qBase = QuantizedLinear(dense, groupSize: 64, bits: 4, mode: .affine)
        let stock = try #require(QLoRALinear.from(linear: qBase, rank: 8, scale: scale) as? QLoRALinear)
        stock.update(parameters: ModuleParameters.unflattened(["lora_a": loraA, "lora_b": loraB]))
        stock.train(false)
        let fast = FastServedQuantizedLoRALinear(linear: qBase, loraA: loraA, loraB: loraB, scale: scale)
        fast.train(false)
        for seqLen in [1, 4] {
            let x = (MLXRandom.normal([1, seqLen, 64], dtype: .float32) * Float(0.2)).asType(dtype)
            let ref = stock(x)
            let act = fast(x)
            eval(ref, act)
            #expect(act.dtype == dtype)
            #expect(BatchProbe.maxAbs(act.asType(.float32), ref.asType(.float32)) <= tol)
        }
        let xOne = (MLXRandom.normal([1, 1, 64], dtype: .float32) * Float(0.2)).asType(dtype)
        fast.loraEnabled = false
        let plain = qBase(xOne)
        let off = fast(xOne)
        eval(plain, off)
        #expect(BatchProbe.maxAbs(off.asType(.float32), plain.asType(.float32)) == 0)
        let fusedStock = try #require(stock.fused() as? QuantizedLinear)
        let fusedFast = try #require(fast.fused() as? QuantizedLinear)
        let fusedOutStock = fusedStock(xOne)
        let fusedOutFast = fusedFast(xOne)
        eval(fusedOutStock, fusedOutFast)
        #expect(BatchProbe.maxAbs(fusedOutFast.asType(.float32), fusedOutStock.asType(.float32)) == 0)
    }
}

extension FusedLoRADeltaKernelTests {
    private func verifyEligibility(stock: LoRAContainer, in model: any LanguageModel) {
        #expect(FastServedLoRAContainer.canWrap(stock, in: model))
        let dora = LoRAContainer(
            configuration: LoRAConfiguration(numLayers: stock.configuration.numLayers, fineTuneType: .dora, loraParameters: stock.configuration.loraParameters),
            parameters: stock.parameters
        )
        #expect(!FastServedLoRAContainer.canWrap(dora, in: model))
        let highRank = LoRAContainer(
            configuration: LoRAConfiguration(numLayers: stock.configuration.numLayers, fineTuneType: .lora, loraParameters: .init(rank: 80, scale: 1.0)),
            parameters: stock.parameters
        )
        #expect(!FastServedLoRAContainer.canWrap(highRank, in: model))
    }

    private func verifyRoundTrip(
        model: any LanguageModel,
        fast: FastServedLoRAContainer,
        quantized: Bool,
        plain: (tokens: [Int32], logits: MLXArray),
        expected: (tokens: [Int32], logits: MLXArray),
        tol: Float
    ) throws {
        let restoredBefore = try greedyTrace(model, steps: 6)
        #expect(BatchProbe.maxAbs(restoredBefore.logits, plain.logits) == 0)

        try MLXInferenceEngine.swapAdapter(nil, for: fast, in: model)
        let installedCount = model.namedModules().filter {
            quantized ? ($0.1 is FastServedQuantizedLoRALinear) : ($0.1 is FastServedLoRALinear)
        }.count
        #expect(installedCount > 0)
        #expect(model.namedModules().allSatisfy { !$0.1.training })

        let firstRun = try greedyTrace(model, steps: 6)
        #expect(firstRun.tokens == expected.tokens)
        #expect(BatchProbe.maxAbs(firstRun.logits, expected.logits) <= tol)

        model.setLoRAEnabled(false)
        model.invalidateCompiledTraces()
        let disabled = try greedyTrace(model, steps: 6)
        #expect(disabled.tokens == plain.tokens)
        #expect(BatchProbe.maxAbs(disabled.logits, plain.logits) == 0)
        model.setLoRAEnabled(true)
        model.invalidateCompiledTraces()

        try MLXInferenceEngine.swapAdapter(fast, for: nil, in: model)
        #expect(MLXInferenceEngine.loraModules(of: model).isEmpty)
        let afterUnload = try greedyTrace(model, steps: 6)
        #expect(BatchProbe.maxAbs(afterUnload.logits, plain.logits) == 0)

        try MLXInferenceEngine.swapAdapter(nil, for: fast, in: model)
        let reloaded = try greedyTrace(model, steps: 6)
        #expect(reloaded.tokens == firstRun.tokens)
        #expect(BatchProbe.maxAbs(reloaded.logits, firstRun.logits) == 0)
        try MLXInferenceEngine.swapAdapter(fast, for: nil, in: model)
    }

    private func verifyUnusedKeyRollback(
        model: any LanguageModel,
        stock: LoRAContainer,
        plain: (tokens: [Int32], logits: MLXArray)
    ) throws {
        var flat = Dictionary(uniqueKeysWithValues: stock.parameters.flattened())
        flat["missing.lora_a"] = MLXArray.ones([64, 8])
        let bad = FastServedLoRAContainer(
            wrapping: LoRAContainer(configuration: stock.configuration, parameters: ModuleParameters.unflattened(flat))
        )
        #expect(throws: BasaltError.self) { try bad.load(into: model) }
        #expect(MLXInferenceEngine.loraModules(of: model).isEmpty)
        let afterError = try greedyTrace(model, steps: 6)
        #expect(BatchProbe.maxAbs(afterError.logits, plain.logits) == 0)

        let ok = FastServedLoRAContainer(wrapping: stock)
        try ok.load(into: model)
        defer { ok.unload(from: model) }
        #expect(throws: BasaltError.self) { try ok.load(into: model) }
        ok.unload(from: model)

        if let loraModel = model as? LoRAModel, loraModel.loraLayers.count >= 2 {
            let block0 = loraModel.loraLayers[0]
            let block1 = loraModel.loraLayers[1]
            let blockPaths = Dictionary(
                model.namedModules().map { (ObjectIdentifier($0.1), $0.0) },
                uniquingKeysWith: { first, _ in first }
            )
            let block1Prefix = blockPaths[ObjectIdentifier(block1)] ?? ""
            let stockKeys = Set(stock.parameters.flattened().map(\.0))
            let preKey = try #require(block1.namedModules().first(where: { key, child in
                let fullPath = block1Prefix.isEmpty ? key : "\(block1Prefix).\(key)"
                return child is Linear && stockKeys.contains("\(fullPath).lora_a") && stockKeys.contains("\(fullPath).lora_b")
            })?.0)
            let preLinear = try #require(block1.namedModules().first(where: { $0.0 == preKey })?.1 as? Linear)
            let block1Wrapped = LoRALinear.from(linear: preLinear, rank: 8, scale: 1.0)
            block1.update(modules: .unflattened([(preKey, block1Wrapped)]))
            defer {
                block1.update(modules: .unflattened([(preKey, block1Wrapped.reverted())]))
            }
            let block0Before = try greedyTrace(model, steps: 4)
            let conflicting = FastServedLoRAContainer(wrapping: stock)
            #expect(throws: BasaltError.self) { try conflicting.load(into: model) }
            #expect(block0.namedModules().allSatisfy { !($0.1 is LoRALayer) })
            let block0After = try greedyTrace(model, steps: 4)
            #expect(BatchProbe.maxAbs(block0After.logits, block0Before.logits) == 0)
        }
    }

    private func tolerance(for dtype: DType) -> Float {
        dtype == .bfloat16 ? 1e-2 : 1e-3
    }

    private func greedyTrace(_ model: any LanguageModel, steps: Int) throws -> (tokens: [Int32], logits: MLXArray) {
        let cache = try model.newCache(parameters: nil)
        var current = MLXArray([Int32(1), 5, 9, 13]).reshaped(1, -1)
        var rows: [MLXArray] = []
        var ids: [Int32] = []
        var state: LMOutput.State?
        for _ in 0 ..< steps {
            let output = model(LMInput.Text(tokens: current), cache: cache, state: state)
            state = output.state
            let last = output.logits[0, -1]
            let next = argMax(last, axis: -1)
            eval([last, next] + cache.flatMap { $0.innerState() })
            let id = next.item(Int32.self)
            rows.append(last)
            ids.append(id)
            current = MLXArray([id]).reshaped(1, 1)
        }
        return (ids, stacked(rows).asType(.float32))
    }
}
