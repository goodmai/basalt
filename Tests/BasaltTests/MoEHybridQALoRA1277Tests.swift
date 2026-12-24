import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("MoE SwitchLinear QA-LoRA zero-dequant merge & hybrid GatedDeltaNet PEFT (#1277, #228)", .serialized)
struct MoEHybridQALoRA1277Tests {
    static var tokens: MLXArray {
        MLXArray(TinyModel.tokens(Conversation.firstTurn).map(Int32.init))[.newAxis]
    }

    @Test("QuantizedSwitchLinear QA-LoRA forward matches group-pooled reference and zero-dequant merge preserves packed weights and scales bit-identically across FP32 and FP16")
    func switchLinearZeroDequantParity() throws {
        try withRandomState(MLXRandom.RandomState(seed: 1277)) {
            let denseWeight = MLXRandom.normal([4, 64, 128], dtype: .float32) * 0.1
            let cases: [(dtype: DType, tolerance: Float, qaGroup: Int, sorted: Bool)] = [
                (.float32, 1e-4, 32, false),
                (.float32, 1e-4, 64, true),
                (.float16, 1e-3, 32, false),
                (.float16, 1e-3, 64, true),
            ]
            for item in cases {
                let sw = SwitchLinear(inputDims: 128, outputDims: 64, numExperts: 4, weight: denseWeight.asType(item.dtype))
                let qsw = QuantizedSwitchLinear(sw, groupSize: 32, bits: 4, mode: .affine)
                let origParams = QALoRASwitchMath.parameters(of: qsw)
                let origW = try #require(origParams["weight"])
                let origS = try #require(origParams["scales"])
                let origB = try #require(origParams["biases"])

                let cfg = QALoRASwitchConfig(rank: 4, groupSize: item.qaGroup, scale: 8.0)
                let qa = try QuantizedQALoRASwitchLinear(switchLinear: qsw, config: cfg)
                let newA = (MLXRandom.normal([4, 128 / item.qaGroup, 4], dtype: .float32) * 0.1).asType(item.dtype)
                let newB = (MLXRandom.normal([4, 4, 64], dtype: .float32) * 0.1).asType(item.dtype)
                qa.update(parameters: ModuleParameters.unflattened(["lora_a": newA, "lora_b": newB]))
                eval(qa.loraA, qa.loraB)

                let x = item.sorted
                    ? (MLXRandom.normal([8, 1, 128], dtype: .float32) * 0.2).asType(item.dtype)
                    : (MLXRandom.normal([2, 3, 1, 1, 128], dtype: .float32) * 0.2).asType(item.dtype)
                let indices = item.sorted
                    ? MLXArray([UInt32(0), 0, 1, 1, 2, 2, 3, 3], [8])
                    : MLXArray([UInt32(0), 2, 1, 3, 2, 0, 3, 1, 0, 1, 2, 3], [2, 3, 2])

                let pooled = mean(x.reshaped(Array(x.shape.dropLast()) + [128 / item.qaGroup, item.qaGroup]), axis: -1)
                let hRef = MLX.gatherMM(pooled, qa.loraA, rhsIndices: indices, sortedIndices: item.sorted)
                let deltaRef = MLXArray(Float(8.0)).asType(item.dtype) * MLX.gatherMM(hRef, qa.loraB, rhsIndices: indices, sortedIndices: item.sorted)
                let refY = qsw(x, indices, sortedIndices: item.sorted) + deltaRef
                let actualY = qa(x, indices, sortedIndices: item.sorted)
                #expect(abs(actualY.asType(.float32) - refY.asType(.float32)).max().item(Float.self) <= item.tolerance)

                let fused = try qa.fusedZeroDequant()
                let fusedParams = QALoRASwitchMath.parameters(of: fused)
                let fusedW = try #require(fusedParams["weight"])
                let fusedS = try #require(fusedParams["scales"])
                let fusedB = try #require(fusedParams["biases"])
                #expect((fusedW .== origW).all().item(Bool.self))
                #expect((fusedS .== origS).all().item(Bool.self))
                let deltaZ = QALoRASwitchMath.zeroDequantDelta(
                    loraA: qa.loraA, loraB: qa.loraB, qaGroupSize: item.qaGroup, targetGroupSize: 32, scale: 8.0
                )
                let expectedBiases = (origB.asType(.float32) + deltaZ).asType(origB.dtype)
                #expect(abs(fusedB.asType(.float32) - expectedBiases.asType(.float32)).max().item(Float.self) <= item.tolerance)

                let fusedY = fused(x, indices, sortedIndices: item.sorted)
                #expect(abs(fusedY.asType(.float32) - actualY.asType(.float32)).max().item(Float.self) <= item.tolerance)

                let reverted = try #require(qa.reverted() as? QuantizedSwitchLinear)
                let revertedY = reverted(x, indices, sortedIndices: item.sorted)
                let baseY = qsw(x, indices, sortedIndices: item.sorted)
                #expect(abs(revertedY.asType(.float32) - baseY.asType(.float32)).max().item(Float.self) == 0)
            }
        }
    }

    @Test("rsLoRA scaling scales SwitchLinear delta by alpha / sqrt(r) instead of alpha / r")
    func switchLinearRSLoRAScaling() throws {
        try withRandomState(MLXRandom.RandomState(seed: 1278)) {
            let sw = SwitchLinear(inputDims: 64, outputDims: 32, numExperts: 4, weight: MLXRandom.normal([4, 32, 64]) * 0.1)
            let qsw = QuantizedSwitchLinear(sw, groupSize: 32, bits: 4, mode: .affine)
            let (rank, alpha): (Int, Float) = (16, 8.0)
            let stdCfg = QALoRASwitchConfig(rank: rank, groupSize: 32, useRSLoRA: false, loraAlpha: alpha)
            let rsCfg = QALoRASwitchConfig(rank: rank, groupSize: 32, useRSLoRA: true, loraAlpha: alpha)
            let stdLayer = try QuantizedQALoRASwitchLinear(switchLinear: qsw, config: stdCfg)
            let rsLayer = try QuantizedQALoRASwitchLinear(switchLinear: qsw, config: rsCfg)
            #expect(abs(stdLayer.scale - alpha / Float(rank)) < 1e-6)
            #expect(abs(rsLayer.scale - alpha / Float(rank).squareRoot()) < 1e-6)

            let (a, b) = (MLXRandom.normal([4, 2, rank]) * 0.1, MLXRandom.normal([4, rank, 32]) * 0.1)
            stdLayer.update(parameters: ModuleParameters.unflattened(["lora_a": a, "lora_b": b]))
            rsLayer.update(parameters: ModuleParameters.unflattened(["lora_a": a, "lora_b": b]))
            let x = MLXRandom.normal([1, 2, 1, 1, 64]) * 0.25
            let idx = MLXArray([UInt32(0), 2, 1, 3], [1, 2, 2])
            let base = qsw(x, idx)
            let expected = (stdLayer(x, idx) - base) * MLXArray(Float(rank).squareRoot())
            #expect(abs((rsLayer(x, idx) - base) - expected).max().item(Float.self) < 1e-4)
        }
    }

    @Test("SwitchLinear QA-LoRA and MoEHybridPEFTApplicator fail closed on non-affine mode, missing biases, incompatible groupSize, invalid rank, and invalid LoRA+ ratio")
    func failClosedValidation() throws {
        try withRandomState(MLXRandom.RandomState(seed: 1279)) {
            let sw = SwitchLinear(inputDims: 64, outputDims: 32, numExperts: 4, weight: MLXRandom.normal([4, 32, 64]) * 0.1)
            let q64 = QuantizedSwitchLinear(sw, groupSize: 64, bits: 4, mode: .affine)
            let smallGroup = try QuantizedQALoRASwitchLinear(switchLinear: q64, config: QALoRASwitchConfig(rank: 4, groupSize: 32, scale: 4.0))
            #expect(!smallGroup.supportsZeroDequantMerge)
            #expect(throws: BasaltError.self) { _ = try smallGroup.fusedZeroDequant() }

            let mx = QuantizedSwitchLinear(sw, groupSize: 32, bits: 4, mode: .mxfp4)
            let mxQA = try QuantizedQALoRASwitchLinear(switchLinear: mx, config: QALoRASwitchConfig(rank: 4, groupSize: 32, scale: 4.0))
            #expect(!mxQA.supportsZeroDequantMerge)
            #expect(throws: BasaltError.self) { _ = try mxQA.fusedZeroDequant() }

            let q32 = QuantizedSwitchLinear(sw, groupSize: 32, bits: 4, mode: .affine)
            let p32 = QALoRASwitchMath.parameters(of: q32)
            let biasless = QuantizedSwitchLinear(
                weight: p32["weight"]!, scales: p32["scales"]!, biases: nil,
                inputDims: 64, outputDims: 32, numExperts: 4, groupSize: 32, bits: 4, mode: .affine
            )
            let biaslessQA = try QuantizedQALoRASwitchLinear(switchLinear: biasless, config: QALoRASwitchConfig(rank: 4, groupSize: 32, scale: 4.0))
            #expect(throws: BasaltError.self) { _ = try biaslessQA.fusedZeroDequant() }

            #expect(throws: BasaltError.self) { _ = try QALoRASwitchLinear(switchLinear: sw, config: QALoRASwitchConfig(rank: 4, groupSize: 24)) }
            #expect(throws: BasaltError.self) { _ = try QALoRASwitchLinear(switchLinear: sw, config: QALoRASwitchConfig(rank: 0, groupSize: 32)) }
            #expect(throws: BasaltError.self) { _ = try QALoRASwitchLinear(switchLinear: sw, config: QALoRASwitchConfig(rank: 4, groupSize: 128)) }
            #expect(throws: BasaltError.self) { _ = try MoEHybridPEFTApplicator.makeOptimizer(baseLR: 1e-4, loraPlusRatio: 0) }
            #expect(throws: BasaltError.self) { _ = try MoEHybridPEFTApplicator.makeOptimizer(baseLR: 1e-4, loraPlusRatio: 300) }

            let denseModel = try TinyModel.make(.qwen3Moe)
            let gateCfg = MoEHybridPEFTConfig(kind: .qaLoRA, rank: 4, groupSize: 32, scale: 4.0, options: .init { $0.targetSuffixes = ["gate_proj"] })
            _ = try MoEHybridPEFTApplicator.apply(to: denseModel, config: gateCfg)
            let upCfg = MoEHybridPEFTConfig(kind: .qaLoRA, rank: 4, groupSize: 32, scale: 4.0, options: .init { $0.targetSuffixes = ["up_proj"] })
            #expect(throws: BasaltError.self) { _ = try MoEHybridPEFTApplicator.apply(to: denseModel, config: upCfg) }
            #expect(throws: BasaltError.self) { _ = try MoEHybridPEFTApplicator.fuseZeroDequant(in: denseModel) }
            #expect(denseModel.namedModules().contains { $0.1 is QALoRASwitchLinear })
        }
    }
}

extension MoEHybridQALoRA1277Tests {
    @Test("TinyModel qwen3Moe applies QA-LoRA zero-dequant merge across SwitchLinear layers with bit-identical packed weights and exact revert (#228)")
    func qwen3MoeZeroDequantMergeAndRevert() throws {
        let model = try withRandomState(MLXRandom.RandomState(seed: 1280)) {
            let m = try TinyModel.make(.qwen3Moe)
            quantize(model: m, groupSize: 32, bits: 4, mode: .affine)
            return m
        }
        let baseOut = model(Self.tokens, cache: nil)
        eval(baseOut)

        let config = MoEHybridPEFTConfig(
            kind: .qaLoRA, rank: 4, groupSize: 32,
            options: .init {
                $0.useRSLoRA = true
                $0.loraAlpha = 8.0
                $0.loraPlusRatio = 16.0
                $0.targetSuffixes = ["gateProj", "upProj", "downProj"]
            }
        )
        let applied = try MoEHybridPEFTApplicator.apply(to: model, config: config)
        #expect(applied.count == 12)
        let step0Out = model(Self.tokens, cache: nil)
        eval(step0Out)
        #expect(abs(baseOut.asType(.float32) - step0Out.asType(.float32)).max().item(Float.self) == 0)

        for (_, mod) in model.namedModules() {
            if let qa = mod as? QuantizedQALoRASwitchLinear {
                let newB = (MLXRandom.normal(qa.loraB.shape, dtype: .float32) * 0.05).asType(qa.loraB.dtype)
                qa.update(parameters: ModuleParameters.unflattened(["lora_b": newB]))
            }
        }
        let groups = try MoEHybridPEFTApplicator.parameterGroups(in: model, baseLR: 1e-4, loraPlusRatio: 16.0)
        #expect(groups.slowKeys.count == 12 && groups.fastKeys.count == 12)
        #expect(groups.fastKeys.allSatisfy { $0.hasSuffix(".lora_b") })
        #expect(groups.slowKeys.allSatisfy { $0.hasSuffix(".lora_a") })
        #expect(abs(groups.fastLR - 1.6e-3) < 1e-7)

        let opt = try MoEHybridPEFTApplicator.makeOptimizer(baseLR: 1e-4, loraPlusRatio: 16.0)
        #expect(abs(opt.effectiveLearningRates.slow - 1e-4) < 1e-7)
        #expect(abs(opt.effectiveLearningRates.fast - 1.6e-3) < 1e-7)

        let adaptedOut = model(Self.tokens, cache: nil)
        eval(adaptedOut)
        let reports = try MoEHybridPEFTApplicator.fuseZeroDequant(in: model)
        #expect(reports.count == 12)
        #expect(reports.allSatisfy { $0.weightBitIdentical && $0.scalesBitIdentical && $0.maxBiasDelta > 0 })
        let fusedOut = model(Self.tokens, cache: nil)
        eval(fusedOut)
        #expect(abs(adaptedOut.asType(.float32) - fusedOut.asType(.float32)).max().item(Float.self) <= 1e-4)

        let fresh = try withRandomState(MLXRandom.RandomState(seed: 1280)) {
            let m = try TinyModel.make(.qwen3Moe)
            quantize(model: m, groupSize: 32, bits: 4, mode: .affine)
            return m
        }
        _ = try MoEHybridPEFTApplicator.apply(to: fresh, config: config)
        let reverted = MoEHybridPEFTApplicator.revert(in: fresh)
        #expect(reverted.count == 12)
        let revertedOut = fresh(Self.tokens, cache: nil)
        eval(revertedOut)
        #expect(abs(baseOut.asType(.float32) - revertedOut.asType(.float32)).max().item(Float.self) == 0)
    }

    @Test("QPiSSA and QDoRA produce non-zero gradients across lora_a, lora_b, and DoRA magnitude on quantized TinyModel qwen3Moe (#228)",
          arguments: [MoEHybridPEFTKind.qpissa, .qdora])
    func qwen3MoeSpectralGradientFlow(kind: MoEHybridPEFTKind) throws {
        let model = try withRandomState(MLXRandom.RandomState(seed: 1281)) {
            let m = try TinyModel.make(.qwen3Moe)
            quantize(model: m, groupSize: 32, bits: 4, mode: .affine)
            return m
        }
        let baseOut = model(Self.tokens, cache: nil)
        eval(baseOut)
        let config = MoEHybridPEFTConfig(
            kind: kind, rank: 4,
            options: .init {
                $0.useRSLoRA = true
                $0.loraAlpha = 8.0
                $0.niterSVD = 2
                $0.targetSuffixes = ["gate_proj", "up_proj", "down_proj"]
                $0.seed = 1281
            }
        )
        let applied = try MoEHybridPEFTApplicator.apply(to: model, config: config)
        #expect(applied.count == 12)

        let gradFn = valueAndGrad(model: model as Module) { _, arrays in
            let logits = model(arrays[0], cache: nil).asType(.float32)
            return [(logits * logits).mean()]
        }
        let (vals, grads) = gradFn(model as Module, [Self.tokens])
        eval(vals, grads)
        let flat = grads.flattened()
        let aGrads = flat.filter { $0.0.hasSuffix(".lora_a") }
        let bGrads = flat.filter { $0.0.hasSuffix(".lora_b") }
        let mGrads = flat.filter { $0.0.hasSuffix(".m") }
        #expect(aGrads.count == 12 && bGrads.count == 12)
        #expect(aGrads.contains { abs($0.1).max().item(Float.self) > 1e-7 })
        #expect(bGrads.contains { abs($0.1).max().item(Float.self) > 1e-7 })
        if kind == .qdora {
            #expect(mGrads.count == 12)
            #expect(mGrads.contains { abs($0.1).max().item(Float.self) > 1e-7 })
        } else {
            #expect(mGrads.isEmpty)
        }
        let reverted = MoEHybridPEFTApplicator.revert(in: model)
        #expect(reverted.count == 12)
        let revertedOut = model(Self.tokens, cache: nil)
        eval(revertedOut)
        #expect(abs(baseOut.asType(.float32) - revertedOut.asType(.float32)).max().item(Float.self) == 0)
    }
}

extension MoEHybridQALoRA1277Tests {
    @Test("MoEHybridPEFTApplicator wraps hybrid GatedDeltaNet projections using snake and camel aliases with zero-dequant QA-LoRA and QPiSSA/QDoRA gradients (#228)")
    func gatedDeltaNetHybridAliasesAndGradients() throws {
        let q4 = try withRandomState(MLXRandom.RandomState(seed: 1282)) {
            let m = try TinyModel.make(.qwen4)
            quantize(model: m, groupSize: 32, bits: 4, mode: .affine)
            return m
        }
        let q4Base = q4(Self.tokens, cache: nil)
        eval(q4Base)
        let qaCfg = MoEHybridPEFTConfig(
            kind: .qaLoRA, rank: 4, groupSize: 32,
            options: .init { $0.useRSLoRA = true; $0.loraAlpha = 8.0; $0.targetSuffixes = ["inProj", "outProj"] }
        )
        let q4Paths = try MoEHybridPEFTApplicator.apply(to: q4, config: qaCfg)
        #expect(q4Paths.count == 15)
        for (_, mod) in q4.namedModules() {
            if let qa = mod as? QuantizedQALoRALinear {
                let newB = (MLXRandom.normal(qa.loraB.shape, dtype: .float32) * 0.05).asType(qa.loraB.dtype)
                qa.update(parameters: ModuleParameters.unflattened(["lora_b": newB]))
            }
        }
        let q4Adapted = q4(Self.tokens, cache: nil)
        eval(q4Adapted)
        let reports = try MoEHybridPEFTApplicator.fuseZeroDequant(in: q4)
        #expect(reports.count == 15)
        #expect(reports.allSatisfy { $0.weightBitIdentical && $0.scalesBitIdentical && $0.maxBiasDelta > 0 })
        let q4Fused = q4(Self.tokens, cache: nil)
        eval(q4Fused)
        #expect(abs(q4Adapted.asType(.float32) - q4Fused.asType(.float32)).max().item(Float.self) <= 1e-4)

        let gdn = try withRandomState(MLXRandom.RandomState(seed: 1283)) { try TinyModel.make(.gdn2) }
        let gdnBase = gdn(Self.tokens, cache: nil)
        eval(gdnBase)
        let gdnCfg = MoEHybridPEFTConfig(
            kind: .qdora, rank: 4,
            options: .init { $0.useRSLoRA = true; $0.loraAlpha = 8.0; $0.targetSuffixes = ["aProj", "b_proj", "oProj"] }
        )
        let gdnPaths = try MoEHybridPEFTApplicator.apply(to: gdn, config: gdnCfg)
        #expect(gdnPaths.count == 10)
        let gradFn = valueAndGrad(model: gdn as Module) { _, arrays in
            let logits = gdn(arrays[0], cache: nil).asType(.float32)
            return [(logits * logits).mean()]
        }
        let (vals, grads) = gradFn(gdn as Module, [Self.tokens])
        eval(vals, grads)
        let flat = grads.flattened()
        #expect(flat.filter { $0.0.hasSuffix(".lora_a") }.contains { abs($0.1).max().item(Float.self) > 1e-7 })
        #expect(flat.filter { $0.0.hasSuffix(".lora_b") }.contains { abs($0.1).max().item(Float.self) > 1e-7 })
        #expect(flat.filter { $0.0.hasSuffix(".m") }.contains { abs($0.1).max().item(Float.self) > 1e-7 })

        let groups = try MoEHybridPEFTApplicator.parameterGroups(in: gdn, baseLR: 2e-4, loraPlusRatio: 8.0)
        #expect(groups.fastKeys.count == 10 && groups.slowKeys.count == 20)
        #expect(abs(groups.fastLR - 1.6e-3) < 1e-7)

        _ = MoEHybridPEFTApplicator.revert(in: gdn)
        let gdnReverted = gdn(Self.tokens, cache: nil)
        eval(gdnReverted)
        #expect(abs(gdnBase.asType(.float32) - gdnReverted.asType(.float32)).max().item(Float.self) == 0)
    }
}
