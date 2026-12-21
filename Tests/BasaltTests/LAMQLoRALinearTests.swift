import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class CustomLAMQProjection: Module, LAMQBaseLinear {
    let inFeatures: Int
    let outFeatures: Int
    @ParameterInfo(key: "weight") var weight: MLXArray

    init(weight: MLXArray) {
        self.outFeatures = weight.dim(0)
        self.inFeatures = weight.dim(1)
        self._weight.wrappedValue = weight
        super.init()
        freeze()
        train(false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        matmul(x, weight.T)
    }
}

private final class TwoLayerLAMQBlock: Module {
    @ModuleInfo(key: "proj_a") var projA: Linear
    @ModuleInfo(key: "proj_b") var projB: Linear

    init(inDim: Int = 64, hiddenDim: Int = 32, outDim: Int = 64) {
        let aDense = Linear(weight: MLXRandom.normal([hiddenDim, inDim], dtype: .bfloat16, key: MLXRandom.key(101)) * 0.2, bias: nil)
        let bDense = Linear(weight: MLXRandom.normal([outDim, hiddenDim], dtype: .bfloat16, key: MLXRandom.key(102)) * 0.2, bias: nil)
        self._projA.wrappedValue = QuantizedLinear(aDense, groupSize: 32, bits: 4, mode: .affine)
        self._projB.wrappedValue = QuantizedLinear(bDense, groupSize: 32, bits: 4, mode: .affine)
        super.init()
        freeze()
        train(false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        projB(projA(x))
    }
}

private enum LAMQLoRATestHelper {
    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func makeMACaQQ8(inDim: Int = 64, outDim: Int = 64, seed: UInt64 = 11) -> MACaQQuantizedLinear {
        let w = (MLXRandom.normal([outDim, inDim], dtype: .float32, key: MLXRandom.key(seed)) * 0.15).asType(.bfloat16)
        let rotated = MACaQMath.rotateBlocks(w, blockSize: 32)
        let q = MLX.quantized(rotated, groupSize: 64, bits: 8, mode: .affine)
        var spec = MACaQLayerSpec(bits: 8, groupSize: 64, mode: .affine, hadamardBlock: 32)
        spec.scaleDType = "\(q.scales.dtype)"
        spec.hasBias = false
        let packed = MACaQPackedWeights(weight: q.wq, scales: q.scales, biases: q.biases)
        let layer = MACaQQuantizedLinear(packed: packed, bias: nil, preScale: MLXArray.ones([inDim], dtype: .bfloat16), spec: spec)
        eval(layer)
        return layer
    }

    static func makeQTIP(inDim: Int = 64, outDim: Int = 64, seed: UInt64 = 29) throws -> QTIPLinear {
        let rhtIn = try #require(KroneckerRHT(dimension: inDim, seed: seed))
        let rhtOut = try #require(KroneckerRHT(dimension: outDim, seed: seed + 1))
        let spec = QTIPLayerSpec(rate: .twoBPW, rhtIn: rhtIn, rhtOut: rhtOut)
        let tileRows = outDim / 16
        let tileCols = inDim / 16
        let tlut = MLXArray(QTIPCodebook.baseLUTValues(rate: .twoBPW), [512, 2]).asType(.float16)
        let tiles = MLXRandom.normal([tileRows * tileCols, 16, 16], scale: 0.25, key: MLXRandom.key(seed + 2))
        let packed = QTIPMetal.encodeTiles(tiles, tlut: tlut, rate: .twoBPW).packed.reshaped(tileRows, tileCols * QTIPRate.twoBPW.wordsPerTile)
        let scales = MLXRandom.uniform(low: 0.5, high: 1.5, [tileRows], key: MLXRandom.key(seed + 3)).asType(.float16)
        eval(packed, scales, tlut)
        return QTIPLinear(packedWeight: packed, rowScales: scales, tlut: tlut, bias: nil, spec: spec)
    }

    static func assertZeroInitParity(base: any UnaryLayer, x: MLXArray, label: String) throws {
        base.train(false)
        let expected = base(x)
        let wrapped = try LAMQLoRALinear(base: base, rank: 4, alpha: 8.0)
        let actual = wrapped(x)
        eval(expected, actual)
        #expect(wrapped.inFeatures == x.dim(-1), "\(label) inFeatures")
        #expect(wrapped.outFeatures == expected.dim(-1), "\(label) outFeatures")
        #expect(wrapped.shape == (expected.dim(-1), x.dim(-1)), "\(label) shape")
        #expect(base.trainableParameters().flattened().isEmpty, "\(label) base frozen")
        let trainableKeys = wrapped.trainableParameters().flattened().map(\.0).sorted()
        #expect(trainableKeys == ["lora_a", "lora_b"], "\(label) trainable keys")
        #expect(arrayEqual(actual, expected).item(Bool.self), "\(label) zero-init exact parity")
        #expect(wrapped.reverted() === base, "\(label) reverted identity")
    }
}

@Suite("LAMQLoRALinear codec-agnostic wrapper, multi-adapter stack, Q8 delta, and TinyModel parity (#1409)")
struct LAMQLoRALinearTests {
    @Test("Zero-init LAMQLoRALinear matches base forward pass across Linear, QuantizedLinear, MACaQ, LAMQTrellisLinear, QTIPLinear, and custom LAMQBaseLinear")
    func zeroInitIdentityAcrossAllCodecs() throws {
        let wBF16 = (MLXRandom.normal([64, 64], dtype: .float32, key: MLXRandom.key(1)) * 0.2).asType(.bfloat16)
        let wF32 = MLXRandom.normal([64, 64], dtype: .float32, key: MLXRandom.key(2)) * 0.2
        let xBF16 = (MLXRandom.normal([2, 64], dtype: .float32, key: MLXRandom.key(3)) * 0.3).asType(.bfloat16)
        let xF32 = MLXRandom.normal([2, 64], dtype: .float32, key: MLXRandom.key(4)) * 0.3

        let dense = Linear(weight: wF32, bias: MLXArray.ones([64], dtype: .float32) * 0.1)
        dense.train(false)
        let affineQ4 = QuantizedLinear(Linear(weight: wBF16, bias: nil), groupSize: 32, bits: 4, mode: .affine)
        let macaqQ8 = LAMQLoRATestHelper.makeMACaQQ8(inDim: 64, outDim: 64, seed: 11)
        let mxfp4 = QuantizedLinear(Linear(weight: wBF16, bias: nil), groupSize: 32, bits: 4, mode: .mxfp4)
        let nvfp4Pack = try QuantAlignedQuantizer.quantize(wBF16, format: .nvfp4, dtype: .bfloat16)
        let nvfp4 = QuantizedLinear(
            weight: nvfp4Pack.wq, bias: nil, scales: nvfp4Pack.scales, biases: nil,
            groupSize: 16, bits: 4, mode: .nvfp4, globalScale: nvfp4Pack.globalScale
        )
        let trellisRTR4 = LAMQTrellisLinear.quantize(weight: wF32, format: .rtr4, seed: 17, outRot: true)
        let trellisLM4 = LAMQTrellisLinear.quantize(weight: wF32, format: .lm4, seed: 19, outRot: false)
        let qtip = try LAMQLoRATestHelper.makeQTIP(inDim: 64, outDim: 64, seed: 29)
        let custom = CustomLAMQProjection(weight: wF32)

        try LAMQLoRATestHelper.assertZeroInitParity(base: dense, x: xF32, label: "Linear")
        try LAMQLoRATestHelper.assertZeroInitParity(base: affineQ4, x: xBF16, label: "AffineQ4")
        try LAMQLoRATestHelper.assertZeroInitParity(base: macaqQ8, x: xBF16, label: "MACaQQ8")
        try LAMQLoRATestHelper.assertZeroInitParity(base: mxfp4, x: xBF16, label: "MXFP4")
        try LAMQLoRATestHelper.assertZeroInitParity(base: nvfp4, x: xBF16, label: "NVFP4")
        try LAMQLoRATestHelper.assertZeroInitParity(base: trellisRTR4, x: xF32, label: "LAMQTrellisRTR4")
        try LAMQLoRATestHelper.assertZeroInitParity(base: trellisLM4, x: xF32, label: "LAMQTrellisLM4")
        try LAMQLoRATestHelper.assertZeroInitParity(base: qtip, x: xF32, label: "QTIPLinear")
        try LAMQLoRATestHelper.assertZeroInitParity(base: custom, x: xF32, label: "CustomLAMQBaseLinear")
    }

    @Test("RSLoRA scaling, loraEnabled toggle, dropout, toPEFTArrays shapes, and invalid init guards")
    func rsloraPEFTAndToggle() throws {
        let standard = LAMQLoRAConfig(rank: 16, alpha: 32.0, useRSLoRA: false)
        let rs = LAMQLoRAConfig(rank: 16, alpha: 32.0, useRSLoRA: true)
        #expect(abs(standard.resolvedScale - 2.0) < 1e-6)
        #expect(abs(rs.resolvedScale - 8.0) < 1e-6)

        let base = QuantizedLinear(Linear(64, 32, bias: false), groupSize: 32, bits: 4, mode: .affine)
        let wrapped = try LAMQLoRALinear(base: base, rank: 4, alpha: 8.0, useRSLoRA: true, dropout: 0.25)
        #expect(wrapped.dropout != nil)
        #expect(abs(wrapped.scale - 4.0) < 1e-6)
        #expect(wrapped.loraA.shape == [64, 4])
        #expect(wrapped.loraB.shape == [4, 32])

        let nonZeroB = MLXRandom.normal([4, 32], dtype: .float32, key: MLXRandom.key(41)) * 0.1
        wrapped.update(parameters: ModuleParameters.unflattened(["lora_b": nonZeroB]))
        wrapped.train(false)

        let x = MLXRandom.normal([2, 64], dtype: .float32, key: MLXRandom.key(42))
        let baseOut = base(x)
        wrapped.loraEnabled = false
        let disabledOut = wrapped(x)
        eval(baseOut, disabledOut)
        #expect(arrayEqual(disabledOut, baseOut).item(Bool.self))

        wrapped.loraEnabled = true
        let enabledOut = wrapped(x)
        eval(enabledOut)
        #expect(LAMQLoRATestHelper.maxAbsDiff(enabledOut, baseOut) > 1e-3)

        let peft = wrapped.toPEFTArrays()
        #expect(peft.loraA.shape == [4, 64] && peft.loraA.dtype == .float32)
        #expect(peft.loraB.shape == [32, 4] && peft.loraB.dtype == .float32)
        #expect(abs(peft.scale - 4.0) < 1e-6)
        let reconDelta = MLXArray(peft.scale) * matmul(x, matmul(peft.loraB, peft.loraA).T)
        #expect(LAMQLoRATestHelper.maxAbsDiff(enabledOut - baseOut, reconDelta) < 1e-5)

        #expect(throws: BasaltError.self) { _ = try LAMQLoRALinear(base: wrapped, rank: 4) }
        #expect(throws: BasaltError.self) { _ = try LAMQLoRALinear(base: base, rank: 0) }
        #expect(throws: BasaltError.self) { _ = try LAMQLoRALinear(base: base, rank: 4, dropout: 1.0) }
    }

    @Test("Signed multi-adapter stacking cancels to base within FP16/BF16 ULP and Q8 delta maintains tight parity")
    func signedMultiAdapterStackAndQ8Parity() throws {
        let wBF = (MLXRandom.normal([64, 64], dtype: .float32, key: MLXRandom.key(51)) * 0.2).asType(.bfloat16)
        let qBase = QuantizedLinear(Linear(weight: wBF, bias: nil), groupSize: 32, bits: 4, mode: .affine)
        let trellisBase = LAMQTrellisLinear.quantize(weight: wBF.asType(.float32), format: .rtr4, seed: 52)
        let a = MLXRandom.normal([64, 8], dtype: .float32, key: MLXRandom.key(53)) * 0.2
        let b = MLXRandom.normal([8, 64], dtype: .float32, key: MLXRandom.key(54)) * 0.2

        for (label, baseLayer, dtype) in [
            ("QuantizedLinear-BF16", qBase as any UnaryLayer, DType.bfloat16),
            ("LAMQTrellis-FP16", trellisBase as any UnaryLayer, DType.float16),
        ] {
            let x = (MLXRandom.normal([2, 64], dtype: .float32, key: MLXRandom.key(55)) * 0.3).asType(dtype)
            baseLayer.train(false)
            let baseOut = baseLayer(x)

            let pos = LAMQLoRAEntry(loraA: a, loraB: b, signedScale: 1.5)
            let neg = LAMQLoRAEntry(loraA: a, loraB: b, signedScale: -1.5)
            let cancelled = try LAMQLoRALinear(base: baseLayer, entries: [pos, neg])
            let cancelledOut = cancelled(x)
            eval(baseOut, cancelledOut)
            #expect(LAMQLoRATestHelper.maxAbsDiff(cancelledOut, baseOut) < 1e-3, "\(label) signed cancellation")

            let denseStack = try LAMQLoRALinear(base: baseLayer, entries: [pos])
            let q8Entry = try LAMQLoRAEntry.quantizedQ8(loraA: a, loraB: b, signedScale: 1.5, groupSize: 64)
            let q8Stack = try LAMQLoRALinear(base: baseLayer, entries: [q8Entry])
            if case .quantized(let qDelta) = q8Entry.payload {
                #expect(qDelta.aCodes.dtype == .uint8 && qDelta.bCodes.dtype == .uint8)
            } else {
                Issue.record("Expected quantized Q8 payload")
            }
            let denseOut = denseStack(x)
            let q8Out = q8Stack(x)
            eval(denseOut, q8Out)
            #expect(LAMQLoRATestHelper.maxAbsDiff(denseOut, baseOut) > 5e-3, "\(label) active delta")
            #expect(LAMQLoRATestHelper.maxAbsDiff(q8Out, denseOut) < 1.5e-2, "\(label) Q8 parity")

            let q8Neg = try LAMQLoRAEntry.quantizedQ8(loraA: a, loraB: b, signedScale: -1.5, groupSize: 64)
            let q8Cancelled = try LAMQLoRALinear(base: baseLayer, entries: [q8Entry, q8Neg])
            let q8CancelledOut = q8Cancelled(x)
            eval(q8CancelledOut)
            #expect(LAMQLoRATestHelper.maxAbsDiff(q8CancelledOut, baseOut) < 1e-3, "\(label) Q8 cancellation")
        }

        let block = TwoLayerLAMQBlock(inDim: 64, hiddenDim: 64, outDim: 64)
        let bx = (MLXRandom.normal([2, 64], dtype: .float32, key: MLXRandom.key(56)) * 0.25).asType(.bfloat16)
        let bBase = block(bx)
        let bundleA = LAMQAdapterBundle(name: "plus", scale: 1.25, matrices: ["proj_a": LAMQLoRAEntry(loraA: a, loraB: b, signedScale: 1.0)])
        let bundleB = LAMQAdapterBundle(name: "minus", scale: -1.25, matrices: ["proj_a": LAMQLoRAEntry(loraA: a, loraB: b, signedScale: 1.0)])
        let q8Stats = try LAMQLoRAAttacher.attach(to: block, adapters: [bundleA, bundleB], quantizeQ8: true, q8GroupSize: 64)
        #expect(q8Stats.wrappedModules == 1 && q8Stats.attachedEntries == 2)
        let bCancelled = block(bx)
        eval(bBase, bCancelled)
        #expect(LAMQLoRATestHelper.maxAbsDiff(bCancelled, bBase) < 1e-3)
        LAMQLoRAAttacher.detach(from: block)
    }
}

@Suite("LAMQLoRAAttacher atomic validation, gradient isolation, and TinyModel parity (#1409)")
struct LAMQLoRAAttacherTests {
    @Test("LAMQLoRAAttacher validates shapes and keys atomically without mutating model on rejection")
    func atomicValidationRejectsWithoutMutation() throws {
        let model = TwoLayerLAMQBlock(inDim: 64, hiddenDim: 32, outDim: 64)
        let origA = model.projA
        let origB = model.projB
        let x = (MLXRandom.normal([2, 64], dtype: .float32, key: MLXRandom.key(61)) * 0.25).asType(.bfloat16)
        let baseOut = model(x)
        eval(baseOut)

        let goodA = LAMQLoRAEntry(
            loraA: MLXRandom.normal([64, 4], key: MLXRandom.key(62)) * 0.1,
            loraB: MLXRandom.normal([4, 32], key: MLXRandom.key(63)) * 0.1,
            signedScale: 1.0
        )
        let badShapeB = LAMQLoRAEntry(
            loraA: MLXRandom.normal([64, 4], key: MLXRandom.key(64)) * 0.1,
            loraB: MLXRandom.normal([4, 64], key: MLXRandom.key(65)) * 0.1,
            signedScale: 1.0
        )

        #expect(throws: BasaltError.self) {
            _ = try LAMQLoRAAttacher.attach(to: model, entriesByKey: ["proj_a": [goodA], "proj_b": [badShapeB]])
        }
        #expect(model.projA === origA && model.projB === origB)
        #expect(arrayEqual(model(x), baseOut).item(Bool.self))

        let goodB = LAMQLoRAEntry(
            loraA: MLXRandom.normal([32, 4], key: MLXRandom.key(66)) * 0.1,
            loraB: MLXRandom.normal([4, 64], key: MLXRandom.key(67)) * 0.1,
            signedScale: 1.0
        )
        let stats = try LAMQLoRAAttacher.attach(to: model, entriesByKey: ["proj_a": [goodA], "proj_b": [goodB]])
        #expect(stats.wrappedModules == 2 && stats.attachedEntries == 2)
        let adaptedOut = model(x)
        eval(adaptedOut)
        #expect(LAMQLoRATestHelper.maxAbsDiff(adaptedOut, baseOut) > 1e-3)

        #expect(throws: BasaltError.self) {
            _ = try LAMQLoRAAttacher.attach(to: model, entriesByKey: ["proj_a": [goodA], "missing_proj": [goodB]])
        }
        #expect(model.projA is LAMQLoRALinear && model.projB is LAMQLoRALinear)
        #expect(arrayEqual(model(x), adaptedOut).item(Bool.self))

        let detached = LAMQLoRAAttacher.detach(from: model)
        #expect(detached.count == 2)
        #expect(model.projA === origA && model.projB === origB)
        #expect(arrayEqual(model(x), baseOut).item(Bool.self))
    }
}

extension LAMQLoRAAttacherTests {

    @Test("valueAndGrad updates ONLY loraA and loraB while quantized and trellis base weights remain frozen and unchanged")
    func valueAndGradOnlyUpdatesLoRAParams() throws {
        let qBase = QuantizedLinear(Linear(64, 32, bias: false), groupSize: 32, bits: 4, mode: .affine)
        let wSnap = qBase.weight + Int32(0)
        let sSnap = qBase.scales + Float(0)
        let wrapped = try LAMQLoRALinear(base: qBase, rank: 4, alpha: 8.0)
        wrapped.train(true)

        let x = MLXRandom.normal([3, 64], dtype: .float32, key: MLXRandom.key(71)) * 0.3
        let target = MLXRandom.normal([3, 32], dtype: .float32, key: MLXRandom.key(72)) * 0.2
        let optimizer = AdamW(learningRate: 1e-3, weightDecay: 0.0)
        let vg = valueAndGrad(model: wrapped) { (layer: LAMQLoRALinear, inputs: MLXArray, tgt: MLXArray) -> MLXArray in
            let diff = layer(inputs) - tgt
            return mean(diff * diff)
        }

        let (loss0, grads0) = vg(wrapped, x, target)
        eval(loss0, grads0)
        let flat0 = Dictionary(uniqueKeysWithValues: grads0.flattened())
        #expect(Set(flat0.keys) == ["lora_a", "lora_b"])
        let gB0 = try #require(flat0["lora_b"])
        let gA0 = try #require(flat0["lora_a"])
        #expect(abs(gB0).max().item(Float.self) > 1e-6)
        #expect(abs(gA0).max().item(Float.self) == 0)

        optimizer.update(model: wrapped, gradients: grads0)
        eval(wrapped, optimizer)

        let (loss1, grads1) = vg(wrapped, x, target)
        eval(loss1, grads1)
        let flat1 = Dictionary(uniqueKeysWithValues: grads1.flattened())
        #expect(Set(flat1.keys) == ["lora_a", "lora_b"])
        #expect(abs(try #require(flat1["lora_a"])).max().item(Float.self) > 1e-6)
        #expect(abs(try #require(flat1["lora_b"])).max().item(Float.self) > 1e-6)

        optimizer.update(model: wrapped, gradients: grads1)
        eval(wrapped, optimizer)
        let loss2 = mean((wrapped(x) - target) * (wrapped(x) - target))
        eval(loss2)
        #expect(loss2.item(Float.self) < loss0.item(Float.self))
        #expect(arrayEqual(qBase.weight, wSnap).item(Bool.self))
        #expect(arrayEqual(qBase.scales, sSnap).item(Bool.self))

        let trellis = LAMQTrellisLinear.quantize(weight: MLXRandom.normal([64, 64], key: MLXRandom.key(73)) * 0.2, format: .rtr4, seed: 74)
        let tCodesSnap = trellis.weight + Int32(0)
        let tScalesSnap = trellis.scales + Float(0)
        let tWrapped = try LAMQLoRALinear(base: trellis, rank: 4, alpha: 8.0)
        let tVG = valueAndGrad(model: tWrapped) { (layer: LAMQLoRALinear, inputs: MLXArray, tgt: MLXArray) -> MLXArray in
            let diff = layer(inputs) - tgt
            return mean(diff * diff)
        }
        let (_, tGrads) = tVG(tWrapped, MLXRandom.normal([2, 64], key: MLXRandom.key(75)), MLXRandom.normal([2, 64], key: MLXRandom.key(76)))
        eval(tGrads)
        #expect(Set(tGrads.flattened().map(\.0)) == ["lora_a", "lora_b"])
        #expect(arrayEqual(trellis.weight, tCodesSnap).item(Bool.self))
        #expect(arrayEqual(trellis.scales, tScalesSnap).item(Bool.self))
    }

    @Test("TinyModel.make(.qwen3Small) quantized model attach, forward, valueAndGrad, and detach full restoration parity (#228)")
    func tinyModelQwen3QuantizedAttachDetachParity() throws {
        let model = try #require(try TinyModel.make(.qwen3Small) as? Qwen3Model)
        quantize(model: model, groupSize: 32, bits: 4, mode: .affine)
        model.train(false)

        let originals = model.namedModules().compactMap { path, mod -> (String, QuantizedLinear)? in
            guard !path.isEmpty, !path.hasSuffix("lm_head"), let q = mod as? QuantizedLinear else { return nil }
            return (path, q)
        }
        #expect(originals.count == 14)

        let prompt = MLXArray([Int32(3), 17, 42, 9])[.newAxis]
        let baseLogits = model(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits
        eval(baseLogits)

        let stats = try LAMQLoRAAttacher.attach(to: model, config: LAMQLoRAConfig(rank: 4, alpha: 8.0, useRSLoRA: true))
        #expect(stats.wrappedModules == 14)
        model.train(false)
        let step0Logits = model(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits
        eval(step0Logits)
        #expect(arrayEqual(step0Logits, baseLogits).item(Bool.self))

        let trainable = model.trainableParameters().flattened()
        #expect(trainable.count == 28)
        #expect(trainable.allSatisfy { $0.0.hasSuffix(".lora_a") || $0.0.hasSuffix(".lora_b") })

        model.train(true)
        let vg = valueAndGrad(model: model) { (m: Qwen3Model, ids: MLXArray, _: MLXArray) -> MLXArray in
            let logits = m(ids, cache: nil).asType(.float32)
            return mean(logits * logits)
        }
        let optimizer = AdamW(learningRate: 1e-2, weightDecay: 0.0)
        for _ in 0 ..< 2 {
            let (_, grads) = vg(model, prompt, prompt)
            #expect(grads.flattened().allSatisfy { $0.0.hasSuffix(".lora_a") || $0.0.hasSuffix(".lora_b") })
            optimizer.update(model: model, gradients: grads)
            eval(model, optimizer)
        }

        model.train(false)
        let adaptedLogits = model(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits
        eval(adaptedLogits)
        #expect(LAMQLoRATestHelper.maxAbsDiff(adaptedLogits, baseLogits) > 1e-4)

        let detached = LAMQLoRAAttacher.detach(from: model)
        #expect(detached.count == 14)
        #expect(!model.namedModules().contains { $0.1 is LAMQLoRALinear })
        let byPath = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        for (path, orig) in originals {
            #expect(byPath[path] === orig)
            #expect(orig.trainableParameters().flattened().isEmpty)
        }
        let restoredLogits = model(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits
        eval(restoredLogits)
        #expect(arrayEqual(restoredLogits, baseLogits).item(Bool.self))
    }
}
