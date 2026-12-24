import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Frontier 2027 M8 PEFT Core Tests")
struct Frontier2027M8PEFTCoreTests {
    @Test("PALRowProfiler computes scale-invariant Lp norms, guards zero rows, and rejects invalid p")
    func palProfilerScaleInvarianceAndGuards() throws {
        let rows: [[Double]] = [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 2.0],
            [3.0, 4.0, 0.0]
        ]
        let s1 = try PALRowProfiler.scaleInvariantScores(rows: rows, p: 2.0)
        let scaled = rows.map { $0.map { $0 * 1000.0 } }
        let s2 = try PALRowProfiler.scaleInvariantScores(rows: scaled, p: 2.0)
        #expect(s1[0] == 0.0)
        #expect(abs(s1[1] - 0.6) < 1e-12)
        #expect(abs(s1[2] - 1.0) < 1e-12)
        for idx in s1.indices {
            #expect(abs(s1[idx] - s2[idx]) < 1e-12)
        }
        #expect(try PALRowProfiler.rowLpNorm([1e-14, -1e-14], p: 2.0) == 0.0)
        #expect(throws: AdapterNumericsError.invalidNormOrder) {
            try PALRowProfiler.rowLpNorm([1.0, 2.0], p: 0.0)
        }
        #expect(throws: AdapterNumericsError.invalidNormOrder) {
            try PALRowProfiler.rowLpNorm([1.0, 2.0], p: .infinity)
        }
        #expect(throws: AdapterNumericsError.nonFiniteInput) {
            try PALRowProfiler.scaleInvariantScores(rows: [[1.0, .nan]], p: 2.0)
        }
    }

    @Test("PALRowMaskState excludes locked rows, rejects non-finite gradients atomically, and resets momentum on lock")
    func palMaskLockAndAtomicGradientRejection() throws {
        var state = try PALRowMaskState(rowCount: 3, colCount: 2)
        var weights: [[Double]] = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        let active = try PALRowProfiler.selectActiveRows(scores: [0.2, 0.9, 0.7], locked: state.lockedMask, budget: 2)
        #expect(active == [1, 2])
        try state.activate(rows: active)

        let goodGrad: [[Double]] = [[0.5, 0.5], [1.0, -1.0], [2.0, 0.5]]
        let cfg = PALOptimizerConfig(learningRate: 0.1, beta1: 0.5, beta2: 0.5, epsilon: 1e-8)
        try state.applyRowGradient(weights: &weights, gradient: goodGrad, config: cfg)
        #expect(weights[0] == [1.0, 2.0])
        #expect(weights[1] != [3.0, 4.0])
        #expect(state.firstMoment[1] != [0.0, 0.0])

        let savedWeights = weights
        let savedState = state
        let badGrad: [[Double]] = [[0.0, 0.0], [0.0, .nan], [0.0, 0.0]]
        #expect(throws: AdapterNumericsError.nonFiniteGradient) {
            try state.applyRowGradient(weights: &weights, gradient: badGrad, config: cfg)
        }
        #expect(weights == savedWeights)
        #expect(state == savedState)

        state.lockAndRelease()
        #expect(state.lockedMask == [false, true, true])
        #expect(state.activeMask == [false, false, false])
        #expect(state.firstMoment[1] == [0.0, 0.0])
        #expect(state.secondMoment[2] == [0.0, 0.0])
        #expect(state.stepCount == 0)

        let next = try PALRowProfiler.selectActiveRows(scores: [0.1, 0.99, 0.88], locked: state.lockedMask, budget: 2)
        #expect(next == [0])
        try state.activate(rows: [0, 1])
        #expect(state.activeMask == [true, false, false])
    }

    @Test("NGLoRASolverCore solves damped SPD Fisher in Double and guards step 0 and zero Fisher")
    func ngLoRASolverAccuracyAndZeroFisherGuard() throws {
        let fisher: [[Double]] = [[4.0, 1.0], [1.0, 3.0]]
        let grad: [Double] = [1.0, -2.0]
        let cfg = NGLoRASolverConfig(damping: 0.5, maxConditionNumber: 1e12)

        let step0 = try NGLoRASolverCore.solveNaturalGradient(fisher: fisher, gradient: grad, stepCount: 0, config: cfg)
        #expect(step0.bypassedZeroFisher == true)
        #expect(step0.naturalGradient == grad)

        let zero = try NGLoRASolverCore.solveNaturalGradient(
            fisher: [[0.0, 0.0], [0.0, 0.0]],
            gradient: grad,
            stepCount: 5,
            config: NGLoRASolverConfig(damping: 1e-8)
        )
        #expect(zero.bypassedZeroFisher == true)
        #expect(zero.naturalGradient == grad)

        let solved = try NGLoRASolverCore.solveNaturalGradient(fisher: fisher, gradient: grad, stepCount: 1, config: cfg)
        #expect(solved.bypassedZeroFisher == false)
        let x = solved.naturalGradient
        let r0 = (4.5 * x[0] + 1.0 * x[1]) - grad[0]
        let r1 = (1.0 * x[0] + 3.5 * x[1]) - grad[1]
        #expect(abs(r0) < 1e-12)
        #expect(abs(r1) < 1e-12)

        let ema = try NGLoRASolverCore.updateFisherEMA(previous: [[0.0, 0.0], [0.0, 0.0]], gradient: [2.0, -1.0], decay: 0.5)
        #expect(abs(ema[0][0] - 2.0) < 1e-12)
        #expect(abs(ema[0][1] + 1.0) < 1e-12)
    }

    @Test("NGLoRASolverCore throws on asymmetric, singular, indefinite, ill-conditioned, and non-finite inputs")
    func ngLoRASolverFailClosedErrors() {
        let cfg = NGLoRASolverConfig(damping: 1e-3, maxConditionNumber: 100.0)
        #expect(throws: AdapterNumericsError.asymmetricFisherMatrix) {
            try NGLoRASolverCore.solveNaturalGradient(fisher: [[2.0, 0.5], [0.0, 2.0]], gradient: [1.0, 1.0], stepCount: 1, config: cfg)
        }
        #expect(throws: AdapterNumericsError.singularFisherMatrix) {
            try NGLoRASolverCore.solveNaturalGradient(fisher: [[-2.0, 0.0], [0.0, 2.0]], gradient: [1.0, 1.0], stepCount: 1, config: cfg)
        }
        #expect(throws: AdapterNumericsError.singularFisherMatrix) {
            try NGLoRASolverCore.solveNaturalGradient(fisher: [[-1.0, 0.0], [0.0, -1.0]], gradient: [1.0, 1.0], stepCount: 1, config: cfg)
        }
        #expect(throws: AdapterNumericsError.illConditionedFisherMatrix) {
            try NGLoRASolverCore.solveNaturalGradient(fisher: [[1000.0, 0.0], [0.0, 1.0]], gradient: [1.0, 1.0], stepCount: 1, config: cfg)
        }
        #expect(throws: AdapterNumericsError.nonFiniteGradient) {
            try NGLoRASolverCore.solveNaturalGradient(fisher: [[2.0, 0.0], [0.0, 2.0]], gradient: [1.0, .infinity], stepCount: 1, config: cfg)
        }
        #expect(throws: AdapterNumericsError.invalidDamping) {
            try NGLoRASolverCore.solveNaturalGradient(
                fisher: [[2.0, 0.0], [0.0, 2.0]],
                gradient: [1.0, 1.0],
                stepCount: 1,
                config: NGLoRASolverConfig(damping: 0.0)
            )
        }
    }
}

private final class UnsupportedQuantizedStub: Linear, Quantized {
    var groupSize: Int { 32 }
    var bits: Int { 4 }
    var mode: QuantizationMode { .affine }
}

private final class ReFreezeContainer: Module {
    @ModuleInfo var ql: QuantizedLinear
    @ModuleInfo var nf4: NF4Linear
    @ModuleInfo var nf4Switch: NF4SwitchLinear

    init(ql: QuantizedLinear, nf4: NF4Linear, nf4Switch: NF4SwitchLinear) {
        self._ql.wrappedValue = ql
        self._nf4.wrappedValue = nf4
        self._nf4Switch.wrappedValue = nf4Switch
        super.init()
    }
}

@Suite("Frontier 2027 M8 PEFT MLX Tests", .serialized)
struct Frontier2027M8PEFTMLXTests {
    @Test("Step-0 zero-B vjp through safeL2Norm is finite and NGLoRA export stays unscaled")
    func stepZeroVJPFinitenessAndUnscaledExport() throws {
        let zeroB = MLXArray.zeros([4, 8], dtype: .float32)
        let cotangent = MLXArray.ones([8], dtype: .float32)
        let (outputs, grads) = vjp(
            { args in [PALNGSupport.safeL2Norm(args[0], axis: 0)] },
            primals: [zeroB],
            cotangents: [cotangent]
        )
        eval(outputs[0], grads[0])
        #expect(isFinite(outputs[0]).all().item(Bool.self))
        #expect(isFinite(grads[0]).all().item(Bool.self))
        #expect(abs(grads[0]).max().item(Float.self) == 0.0)

        let weight = MLXRandom.normal([8, 16], dtype: .float32, key: MLXRandom.key(801))
        let bias = MLXRandom.normal([8], dtype: .float32, key: MLXRandom.key(802))
        let adapter = try PALNGSupport.makeNGLoRA(linear: Linear(weight: weight, bias: bias), rank: 2, scale: 2.5, seed: 7)
        let gradA = MLXRandom.normal([16, 2], dtype: .float32, key: MLXRandom.key(803))
        let gradB = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(804))
        try adapter.applyNaturalGradientStep(
            fisher: [[2.0, 0.2], [0.2, 1.5]],
            gradA: gradA,
            gradB: gradB,
            learningRate: 0.1,
            config: NGLoRASolverConfig(damping: 0.1)
        )
        #expect(adapter.stepCount == 1)
        let scaledDelta = adapter.materializeDeltaWeight()
        let exported = adapter.exportUnscaledState()
        let unscaledA = try #require(exported.parameters["lora_a"])
        let unscaledB = try #require(exported.parameters["lora_b"])
        let recomputed = matmul(unscaledB.T, unscaledA.T) * MLXArray(exported.scale)
        eval(scaledDelta, recomputed)
        #expect(exported.scale == 2.5)
        #expect(abs(scaledDelta - recomputed).max().item(Float.self) < 1e-5)

        let wBefore = PALNGSupport.snapshot(adapter.loraA)
        #expect(throws: AdapterNumericsError.singularFisherMatrix) {
            try adapter.applyNaturalGradientStep(
                fisher: [[-2.0, 0.0], [0.0, 2.0]],
                gradA: gradA,
                gradB: gradB,
                learningRate: 0.1,
                config: NGLoRASolverConfig(damping: 0.1)
            )
        }
        eval(adapter.loraA, wBefore)
        #expect(abs(adapter.loraA - wBefore).max().item(Float.self) == 0.0)
        #expect(adapter.stepCount == 1)
    }

    @Test("Unknown Quantized subclass is refused explicitly without dense fallthrough")
    func unknownQuantizedRefused() {
        let stub = UnsupportedQuantizedStub(weight: MLXArray.zeros([8, 8], dtype: .uint32))
        #expect(throws: BasaltError.self) {
            _ = try PALNGSupport.makePAL(linear: stub, scale: 1.0, activeRows: [0])
        }
        #expect(throws: BasaltError.self) {
            _ = try PALNGSupport.makeNGLoRA(linear: stub, rank: 2, scale: 1.0, seed: 1)
        }
    }

    @Test("reFreezeQuantizedModules keeps QuantizedLinear, NF4Linear, and NF4SwitchLinear frozen after unfreeze")
    func reFreezeQuantizedModulesIncludesNF4() throws {
        let w = MLXRandom.normal([8, 32], dtype: .bfloat16, key: MLXRandom.key(810))
        let ql = QuantizedLinear(weight: w, bias: nil, groupSize: 32, bits: 4, mode: .mxfp4)
        let nf4 = NF4Linear(dense: w.asType(.float32), bias: nil, groupSize: 32)
        let sw = SwitchLinear(inputDims: 32, outputDims: 8, numExperts: 2, bias: false)
        let nf4Sw = NF4SwitchLinear(sw, groupSize: 32)
        let container = ReFreezeContainer(ql: ql, nf4: nf4, nf4Switch: nf4Sw)
        container.unfreeze()
        PHMAdapterApplicator.reFreezeQuantizedModules(in: container)
        #expect(container.ql.trainableParameters().flattened().isEmpty)
        #expect(container.nf4.trainableParameters().flattened().isEmpty)
        #expect(container.nf4Switch.trainableParameters().flattened().isEmpty)
    }
}

extension Frontier2027M8PEFTMLXTests {
    @Test("DJ-1 matrix verifies forward matches fused, dtype preservation, bias, scale, and revert across all formats")
    func dj1FormatBiasScaleMatrix() throws {
        let wBase = MLXRandom.normal([16, 64], dtype: .float32, key: MLXRandom.key(820)) * 0.2
        let bBase = MLXRandom.normal([16], dtype: .float32, key: MLXRandom.key(821)) * 0.1
        let xBase = MLXRandom.normal([2, 64], dtype: .float32, key: MLXRandom.key(822)) * 0.5
        let nvPack = QuantAlignedQuantizer.repackNVFP4(wBase.asType(.bfloat16), dtype: .bfloat16, directGlobalScale: false)
        let rgsPack = QuantAlignedQuantizer.repackNVFP4(wBase.asType(.bfloat16), dtype: .bfloat16, directGlobalScale: true)

        let cases: [(name: String, layer: Linear, inputDType: DType, fuseTol: Float)] = [
            ("dense-fp32", Linear(weight: wBase, bias: bBase), .float32, 1e-4),
            ("dense-bf16", Linear(weight: wBase.asType(.bfloat16), bias: bBase.asType(.bfloat16)), .bfloat16, 2e-2),
            ("affine-f16", QuantizedLinear(weight: wBase.asType(.float16), bias: bBase.asType(.float16), groupSize: 64, bits: 4, mode: .affine), .float16, 0.25),
            ("affine-bf16", QuantizedLinear(weight: wBase.asType(.bfloat16), bias: bBase.asType(.bfloat16), groupSize: 64, bits: 4, mode: .affine), .bfloat16, 0.35),
            ("mxfp4", QuantizedLinear(weight: wBase.asType(.bfloat16), bias: bBase.asType(.bfloat16), groupSize: 32, bits: 4, mode: .mxfp4), .bfloat16, 0.35),
            ("mxfp8", QuantizedLinear(weight: wBase.asType(.bfloat16), bias: bBase.asType(.bfloat16), groupSize: 32, bits: 8, mode: .mxfp8), .bfloat16, 0.08),
            ("nvfp4", QuantizedLinear(weight: nvPack.wq, bias: bBase.asType(.bfloat16), scales: nvPack.scales, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: nvPack.globalScale), .bfloat16, 0.35),
            ("nf4", NF4Linear(dense: wBase, bias: bBase, groupSize: 32), .float32, 0.35),
            ("raon1", Raon1GlobalScaledLinear(weight: rgsPack.wq, scales: rgsPack.scales, globalScale: rgsPack.globalScale, bias: bBase.asType(.bfloat16)), .bfloat16, 0.35)
        ]

        for entry in cases {
            try assertPALMatrixCase(name: entry.name, layer: entry.layer, x: xBase.asType(entry.inputDType), fuseTol: entry.fuseTol)
            try assertNGLoRAMatrixCase(name: entry.name, layer: entry.layer, x: xBase.asType(entry.inputDType), fuseTol: entry.fuseTol)
        }
    }

    @Test("TinyModel photon downcast wraps a linear layer with exact parity, finite gradients, and clean revert")
    func photonDowncastParityAndGradients() throws {
        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        photon.train(false)
        let tokens = MLXArray([Int32(1), 2, 3, 4], [1, 4])
        let baseline = photon(tokens, cache: nil)
        eval(baseline)

        let target = try #require(photon.namedModules().first { $0.1 is Linear && !($0.1 is any Quantized) })
        let baseLinear = try #require(target.1 as? Linear)
        let adapted = try PALNGSupport.makeNGLoRA(linear: baseLinear, rank: 2, scale: 2.5, seed: 42)
        PALNGSupport.applyUpdates(in: photon, updates: [(target.0, adapted)])

        let wrappedOut = photon(tokens, cache: nil)
        eval(wrappedOut)
        #expect(abs(baseline - wrappedOut).max().item(Float.self) < 1e-5)

        let (outDim, inDim) = baseLinear.shape
        let sampleX = MLXRandom.normal([2, inDim], dtype: adapted.loraA.dtype, key: MLXRandom.key(830))
        eval(sampleX)
        guard let adaptedModule = adapted as? NGLoRALinear else {
            Issue.record("expected NGLoRALinear on dense tiny photon layer")
            return
        }
        let stepFn = valueAndGrad(model: adaptedModule) { module, arrays in
            [sum(square(module(arrays[0]).asType(.float32)))]
        }
        let (_, grads) = stepFn(adaptedModule, [sampleX])
        let flatGrads = Dictionary(uniqueKeysWithValues: grads.flattened())
        let gradA = try #require(flatGrads["lora_a"])
        let gradB = try #require(flatGrads["lora_b"])
        eval(gradA, gradB)
        #expect(isFinite(gradA).all().item(Bool.self))
        #expect(isFinite(gradB).all().item(Bool.self))
        #expect(adapted.loraB.dim(1) == outDim)
        #expect(!adapted.namedModules().contains(where: { $0.0.contains("originalSnapshot") || $0.0.contains("customBase") }))

        let reverted = PALNGSupport.revert(in: photon)
        #expect(reverted == [target.0])
        let afterRevert = photon(tokens, cache: nil)
        eval(afterRevert)
        #expect(abs(baseline - afterRevert).max().item(Float.self) < 1e-5)
    }

    private func assertPALMatrixCase(name: String, layer: Linear, x: MLXArray, fuseTol: Float) throws {
        let baseline = layer(x)
        let pal = try PALNGSupport.makePAL(linear: layer, scale: 2.5, activeRows: [0, 3])
        let (outDim, inDim) = layer.shape
        let delta = MLXRandom.normal([outDim, inDim], dtype: .float32, key: MLXRandom.key(840)) * 0.05
        eval(delta)
        pal.update(parameters: .unflattened(["row_delta": delta]))
        let adaptedOut = pal(x)
        let beforeLock = PALNGSupport.snapshot(adaptedOut)
        pal.lockActiveRows()
        let afterLock = pal(x)
        let fused = try #require(pal.fused() as? Linear)
        let fusedOut = fused(x)
        let reverted = try #require(pal.reverted() as? Linear)
        let revertedOut = reverted(x)
        eval(baseline, adaptedOut, beforeLock, afterLock, fusedOut, revertedOut)

        #expect(adaptedOut.dtype == baseline.dtype, "PAL dtype mismatch for \(name)")
        #expect(abs(beforeLock - afterLock).max().item(Float.self) < 1e-5, "PAL lock jump for \(name)")
        #expect(abs(adaptedOut.asType(.float32) - fusedOut.asType(.float32)).max().item(Float.self) < fuseTol, "PAL fuse mismatch for \(name)")
        #expect(abs(baseline.asType(.float32) - revertedOut.asType(.float32)).max().item(Float.self) < 1e-5, "PAL revert mismatch for \(name)")
        assertQuantizedMetadataPreserved(name: name, original: layer, fused: fused)
    }

    private func assertNGLoRAMatrixCase(name: String, layer: Linear, x: MLXArray, fuseTol: Float) throws {
        let baseline = layer(x)
        let ng = try PALNGSupport.makeNGLoRA(linear: layer, rank: 2, scale: 2.5, seed: 11)
        let (outDim, _) = layer.shape
        let bVal = MLXRandom.normal([2, outDim], dtype: ng.loraB.dtype, key: MLXRandom.key(850)) * 0.05
        eval(bVal)
        ng.update(parameters: .unflattened(["lora_b": bVal]))
        let adaptedOut = ng(x)
        let fused = try #require(ng.fused() as? Linear)
        let fusedOut = fused(x)
        let reverted = try #require(ng.reverted() as? Linear)
        let revertedOut = reverted(x)
        eval(baseline, adaptedOut, fusedOut, revertedOut)

        #expect(adaptedOut.dtype == baseline.dtype, "NGLoRA dtype mismatch for \(name)")
        #expect(abs(adaptedOut.asType(.float32) - fusedOut.asType(.float32)).max().item(Float.self) < fuseTol, "NGLoRA fuse mismatch for \(name)")
        #expect(abs(baseline.asType(.float32) - revertedOut.asType(.float32)).max().item(Float.self) < 1e-5, "NGLoRA revert mismatch for \(name)")
        assertQuantizedMetadataPreserved(name: name, original: layer, fused: fused)
    }

    private func assertQuantizedMetadataPreserved(name: String, original: Linear, fused: Linear) {
        if original is any Quantized {
            #expect(fused.trainableParameters().flattened().isEmpty, "fused \(name) must be frozen")
        }
        if let origBias = original.bias {
            let fusedBias = fused.bias
            #expect(fusedBias != nil, "fused \(name) dropped bias")
            if let fusedBias {
                eval(origBias, fusedBias)
                #expect(abs(origBias.asType(.float32) - fusedBias.asType(.float32)).max().item(Float.self) < 1e-5, "fused \(name) bias drifted")
            }
        } else {
            #expect(fused.bias == nil, "fused \(name) invented bias")
        }
        guard let origQL = original as? QuantizedLinear, let fusedQL = fused as? QuantizedLinear else { return }
        if origQL.mode == .affine {
            #expect(fusedQL.scales.dtype == origQL.scales.dtype, "fused \(name) scales dtype drifted")
            #expect(fusedQL.biases?.dtype == origQL.biases?.dtype, "fused \(name) biases dtype drifted")
        } else if origQL.mode == .mxfp8 || origQL.mode == .mxfp4 {
            #expect(fusedQL.biases == nil, "fused \(name) must have nil biases")
            #expect(fusedQL.globalScale == nil, "fused \(name) must have nil globalScale")
        } else if origQL.mode == .nvfp4 {
            #expect(fusedQL.globalScale != nil, "fused \(name) must preserve globalScale")
            #expect(fusedQL.biases == nil, "fused \(name) must have nil biases")
        }
    }
}
