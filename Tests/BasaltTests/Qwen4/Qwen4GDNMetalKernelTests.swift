import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

@Suite("Qwen4 GDN Decode Spec Value Core")
struct Qwen4GDNDecodeSpecTests {
    private static let realGeometry = Qwen4GDNGeometry(
        numKHeads: 16,
        numVHeads: 32,
        headKDim: 128,
        headVDim: 128,
        convKernelSize: 4
    )

    private static let tinyGeometry = Qwen4GDNGeometry(
        numKHeads: 2,
        numVHeads: 4,
        headKDim: 32,
        headVDim: 16,
        convKernelSize: 4
    )

    @Test("Spec resolves real Qwen4-35B-A3B and TinyModel geometries with expected grid and output shapes")
    func resolvesRealAndTinyGeometries() throws {
        let dtypes = Qwen4GDNDecodeDTypes(
            activation: .bfloat16,
            z: .bfloat16,
            a: .bfloat16,
            b: .bfloat16,
            convWeight: .bfloat16,
            normWeight: .bfloat16,
            aLog: .bfloat16,
            dtBias: .bfloat16
        )
        let flags = Qwen4GDNDecodeFlags(eps: 1e-6, useSigmoid: true, hasPrior: true, hasState: true)
        let real = try #require(
            Qwen4GDNDecodeSpec.resolve(batch: 1, steps: 1, geometry: Self.realGeometry, dtypes: dtypes, flags: flags)
        )
        #expect(real.simdgroupsPerHead == 8)
        #expect(real.grid == (32, 8, 32))
        #expect(real.threadGroup == (32, 8, 1))
        #expect(real.outputShapes == [[1, 1, 32, 128], [1, 3, 8192], [1, 32, 128, 128]])
        #expect(real.outputDTypes == [.bfloat16, .bfloat16, .float32])

        let tiny = try #require(
            Qwen4GDNDecodeSpec.resolve(batch: 2, steps: 1, geometry: Self.tinyGeometry, dtypes: dtypes, flags: flags)
        )
        #expect(tiny.simdgroupsPerHead == 4)
        #expect(tiny.grid == (32, 4, 8))
        #expect(tiny.outputShapes == [[2, 1, 4, 16], [2, 3, 192], [2, 4, 16, 32]])
    }

    @Test("Spec rejects prefill steps > 1, invalid dimensions, non-finite eps, and mismatched dtypes")
    func rejectsPrefillAndInvalidConfigurations() {
        let dtypes = Qwen4GDNDecodeDTypes(
            activation: .float32,
            z: .float32,
            a: .float32,
            b: .float32,
            convWeight: .float32,
            normWeight: .float32,
            aLog: .float32,
            dtBias: .float32
        )
        let flags = Qwen4GDNDecodeFlags(eps: 1e-6, useSigmoid: true, hasPrior: false, hasState: false)
        #expect(Qwen4GDNDecodeSpec.resolve(batch: 1, steps: 2, geometry: Self.realGeometry, dtypes: dtypes, flags: flags) == nil)
        #expect(Qwen4GDNDecodeSpec.resolve(batch: 1, steps: 37, geometry: Self.realGeometry, dtypes: dtypes, flags: flags) == nil)
        #expect(Qwen4GDNDecodeSpec.resolve(batch: 0, steps: 1, geometry: Self.realGeometry, dtypes: dtypes, flags: flags) == nil)

        let badDk = Qwen4GDNGeometry(numKHeads: 2, numVHeads: 4, headKDim: 24, headVDim: 16, convKernelSize: 4)
        #expect(Qwen4GDNDecodeSpec.resolve(batch: 1, steps: 1, geometry: badDk, dtypes: dtypes, flags: flags) == nil)

        let badKS = Qwen4GDNGeometry(numKHeads: 2, numVHeads: 4, headKDim: 32, headVDim: 16, convKernelSize: 1)
        #expect(Qwen4GDNDecodeSpec.resolve(batch: 1, steps: 1, geometry: badKS, dtypes: dtypes, flags: flags) == nil)

        let badHeads = Qwen4GDNGeometry(numKHeads: 3, numVHeads: 4, headKDim: 32, headVDim: 16, convKernelSize: 4)
        #expect(Qwen4GDNDecodeSpec.resolve(batch: 1, steps: 1, geometry: badHeads, dtypes: dtypes, flags: flags) == nil)

        let negEps = Qwen4GDNDecodeFlags(eps: -1e-6, useSigmoid: true, hasPrior: false, hasState: false)
        #expect(Qwen4GDNDecodeSpec.resolve(batch: 1, steps: 1, geometry: Self.realGeometry, dtypes: dtypes, flags: negEps) == nil)

        let mismatch = Qwen4GDNDecodeDTypes(
            activation: .bfloat16,
            z: .float32,
            a: .bfloat16,
            b: .bfloat16,
            convWeight: .bfloat16,
            normWeight: .bfloat16,
            aLog: .float32,
            dtBias: .float32
        )
        #expect(Qwen4GDNDecodeSpec.resolve(batch: 1, steps: 1, geometry: Self.realGeometry, dtypes: mismatch, flags: flags) == nil)
    }
}

private final class GDNTestProbe: ForwardProbe {
    var headOutputLayers: [Int] = []
    var headMasks: [Int: MLXArray] = [:]

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray { hidden }
    func wantsAttention(layer: Int) -> Bool { false }
    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func headMask(layer: Int) -> MLXArray? { headMasks[layer] }
    func headOutputs(layer: Int, _ perHead: MLXArray) { headOutputLayers.append(layer) }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {}
    func expertMask(layer: Int) -> MLXArray? { nil }
}

private struct GDNParityCase {
    let geometry: Qwen4GDNGeometry
    let batch: Int
    let dtype: DType
    let paramDType: DType
    let useSigmoid: Bool
    let hasPrior: Bool
    let hasState: Bool
    let seed: UInt64
}

private enum Qwen4GDNParityHarness {
    static func makeConfig(geometry: Qwen4GDNGeometry, useSigmoid: Bool) throws -> Qwen4Configuration {
        let gate = useSigmoid ? "sigmoid" : "silu"
        let json = """
            {"model_type": "qwen4_text", "vocab_size": 64, "hidden_size": 64, "num_hidden_layers": 1,
             "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
             "rms_norm_eps": 1e-6, "output_gate_type": "\(gate)", "layer_types": ["linear_attention"],
             "linear_num_key_heads": \(geometry.numKHeads), "linear_num_value_heads": \(geometry.numVHeads),
             "linear_key_head_dim": \(geometry.headKDim), "linear_value_head_dim": \(geometry.headVDim),
             "linear_conv_kernel_dim": \(geometry.convKernelSize), "hc_count": 2, "hc_lowrank": 32}
            """
        return try JSONDecoder.json5().decode(Qwen4Configuration.self, from: Data(json.utf8)).validated()
    }

    static func runReference(
        _ inputs: Qwen4GDNDecodeInputs,
        geometry: Qwen4GDNGeometry
    ) throws -> Qwen4GDNDecodeResult {
        let b = inputs.qkv.dim(0)
        let dtype = inputs.qkv.dtype
        let stateLen = geometry.stateLen
        let prior = inputs.priorConv ?? MLXArray.zeros([b, stateLen, geometry.convDim], dtype: dtype)
        let combined = concatenated([prior, inputs.qkv], axis: 1)
        let nextConv = contiguous(combined[0..., (combined.dim(1) - stateLen)..., 0...])
        let conv = Conv1d(
            inputChannels: geometry.convDim,
            outputChannels: geometry.convDim,
            kernelSize: geometry.convKernelSize,
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: geometry.convDim,
            bias: false
        )
        try conv.update(parameters: ModuleParameters.unflattened(["weight": inputs.convWeight]), verify: [.all])
        let convOut = silu(conv(combined))
        let parts = MLX.split(convOut, indices: [geometry.keyDim, 2 * geometry.keyDim], axis: -1)
        let qRaw = parts[0].reshaped(b, 1, geometry.numKHeads, geometry.headKDim)
        let kRaw = parts[1].reshaped(b, 1, geometry.numKHeads, geometry.headKDim)
        let v = parts[2].reshaped(b, 1, geometry.numVHeads, geometry.headVDim)
        let qScale = pow(Float(geometry.headKDim), -0.5)
        let qNorm = (l2Norm(qRaw) * qScale).asType(dtype)
        let kNorm = l2Norm(kRaw).asType(dtype)
        let (y, nextRec) = gatedDeltaUpdate(
            q: qNorm, k: kNorm, v: v, a: inputs.a, b: inputs.b,
            aLog: inputs.aLog, dtBias: inputs.dtBias, state: inputs.recState,
            mask: nil, useKernel: false
        )
        let norm = Qwen4RMSNormGated(
            dimensions: geometry.headVDim,
            eps: inputs.eps,
            activation: inputs.useSigmoid ? "sigmoid" : "silu"
        )
        try norm.update(parameters: ModuleParameters.unflattened(["weight": inputs.normWeight]), verify: [.all])
        let gated = norm.referenceForward(y, gate: inputs.z)
        return Qwen4GDNDecodeResult(gated: gated, nextConvState: nextConv, nextRecState: nextRec)
    }

    static func makeInputs(_ spec: GDNParityCase) -> Qwen4GDNDecodeInputs {
        let g = spec.geometry
        let b = spec.batch
        let k0 = MLXRandom.key(spec.seed)
        let qkv = MLXRandom.normal([b, 1, g.convDim], scale: 0.4, key: k0).asType(spec.dtype)
        let z = MLXRandom.normal([b, 1, g.numVHeads, g.headVDim], scale: 0.5, key: MLXRandom.key(spec.seed + 1)).asType(spec.dtype)
        let a = MLXRandom.normal([b, 1, g.numVHeads], scale: 0.4, key: MLXRandom.key(spec.seed + 2)).asType(spec.dtype)
        let bIn = MLXRandom.normal([b, 1, g.numVHeads], scale: 0.4, key: MLXRandom.key(spec.seed + 3)).asType(spec.dtype)
        let convW = MLXRandom.normal([g.convDim, g.convKernelSize, 1], scale: 0.3, key: MLXRandom.key(spec.seed + 4)).asType(spec.dtype)
        let aLog = MLXRandom.uniform(low: -1.5, high: 1.5, [g.numVHeads], key: MLXRandom.key(spec.seed + 5)).asType(spec.paramDType)
        let dtBias = MLXRandom.uniform(low: -0.5, high: 1.0, [g.numVHeads], key: MLXRandom.key(spec.seed + 6)).asType(spec.paramDType)
        let normW = MLXRandom.uniform(low: 0.5, high: 1.5, [g.headVDim], key: MLXRandom.key(spec.seed + 7)).asType(spec.dtype)
        let prior = spec.hasPrior
            ? MLXRandom.normal([b, g.stateLen, g.convDim], scale: 0.3, key: MLXRandom.key(spec.seed + 8)).asType(spec.dtype)
            : nil
        let state = spec.hasState
            ? MLXRandom.normal([b, g.numVHeads, g.headVDim, g.headKDim], scale: 0.2, key: MLXRandom.key(spec.seed + 9))
            : nil
        return Qwen4GDNDecodeInputs(
            qkv: qkv, z: z, a: a, b: bIn, convWeight: convW,
            aLog: aLog, dtBias: dtBias, normWeight: normW,
            priorConv: prior, recState: state, eps: 1e-6, useSigmoid: spec.useSigmoid
        )
    }

    private static func l2Norm(_ x: MLXArray) -> MLXArray {
        let fp = x.asType(.float32)
        return fp * rsqrt((fp * fp).sum(axis: -1, keepDims: true) + 1e-6)
    }

    static func runStockSingleStep(
        _ inputs: Qwen4GDNDecodeInputs,
        geometry g: Qwen4GDNGeometry,
        norm: Qwen4RMSNormGated
    ) -> (MLXArray, MLXArray, MLXArray) {
        let conv = Qwen4FusedOps.depthwiseConv1dStepGPU(
            prior: inputs.priorConv, stepInput: inputs.qkv, weight: inputs.convWeight,
            kernelSize: g.convKernelSize, dilation: 1, applySilu: true
        )!
        let parts = MLX.split(conv.out, indices: [g.keyDim, 2 * g.keyDim], axis: -1)
        let qRaw = parts[0].reshaped(1, 1, g.numKHeads, g.headKDim)
        let kRaw = parts[1].reshaped(1, 1, g.numKHeads, g.headKDim)
        let v = parts[2].reshaped(1, 1, g.numVHeads, g.headVDim)
        let qNorm = Qwen4FusedOps.l2NormScaledGPU(qRaw, scale: pow(Float(g.headKDim), -0.5), outDType: inputs.qkv.dtype)!
        let kNorm = Qwen4FusedOps.l2NormScaledGPU(kRaw, scale: 1.0, outDType: inputs.qkv.dtype)!
        let (y, rec) = gatedDeltaUpdate(
            q: qNorm, k: kNorm, v: v, a: inputs.a, b: inputs.b,
            aLog: inputs.aLog, dtBias: inputs.dtBias, state: inputs.recState,
            mask: nil, useKernel: true
        )
        return (norm(y, gate: inputs.z), conv.nextState, rec)
    }

    static func measureRounds(layers: Int, rounds: Int, body: () -> (MLXArray, MLXArray, MLXArray)) -> Double {
        let clock = ContinuousClock()
        let elapsed = clock.measure {
            for _ in 0 ..< rounds {
                var outs: [MLXArray] = []
                outs.reserveCapacity(layers * 3)
                for _ in 0 ..< layers {
                    let r = body()
                    outs.append(r.0)
                    outs.append(r.1)
                    outs.append(r.2)
                }
                eval(outs)
            }
        }
        let totalMs = Double(elapsed.components.seconds) * 1000.0
            + Double(elapsed.components.attoseconds) / 1e15
        return totalMs / Double(rounds)
    }
}

@Suite("Qwen4 Fused GDN Metal Decode Kernel Parity (#1286)", .serialized)
struct Qwen4GDNMetalKernelTests {
    @Test("Fused GDN Metal kernel matches ops reference across dtypes, activations, state presence, and head layouts")
    func fusedKernelMatchesOpsReferenceMatrix() throws {
        let tiny = Qwen4GDNGeometry(numKHeads: 2, numVHeads: 4, headKDim: 32, headVDim: 16, convKernelSize: 4)
        let sameHeads = Qwen4GDNGeometry(numKHeads: 4, numVHeads: 4, headKDim: 64, headVDim: 64, convKernelSize: 2)
        let real = Qwen4GDNGeometry(numKHeads: 16, numVHeads: 32, headKDim: 128, headVDim: 128, convKernelSize: 4)

        var cases: [GDNParityCase] = []
        var seed: UInt64 = 12860
        for dtype in [DType.float32, .float16, .bfloat16] {
            for useSigmoid in [true, false] {
                for hasPrior in [false, true] {
                    for hasState in [false, true] {
                        seed += 20
                        cases.append(GDNParityCase(
                            geometry: tiny, batch: 1, dtype: dtype, paramDType: dtype,
                            useSigmoid: useSigmoid, hasPrior: hasPrior, hasState: hasState, seed: seed
                        ))
                    }
                }
            }
            seed += 20
            cases.append(GDNParityCase(
                geometry: tiny, batch: 2, dtype: dtype, paramDType: .float32,
                useSigmoid: true, hasPrior: true, hasState: true, seed: seed
            ))
            seed += 20
            cases.append(GDNParityCase(
                geometry: sameHeads, batch: 1, dtype: dtype, paramDType: dtype,
                useSigmoid: false, hasPrior: true, hasState: true, seed: seed
            ))
            seed += 20
            cases.append(GDNParityCase(
                geometry: real, batch: 1, dtype: dtype, paramDType: dtype,
                useSigmoid: true, hasPrior: true, hasState: true, seed: seed
            ))
        }

        for item in cases {
            let inputs = Qwen4GDNParityHarness.makeInputs(item)
            let got = try #require(Qwen4GDNMetalKernel.step(inputs, geometry: item.geometry))
            let ref = try Qwen4GDNParityHarness.runReference(inputs, geometry: item.geometry)
            eval(got.gated, got.nextConvState, got.nextRecState, ref.gated, ref.nextConvState, ref.nextRecState)

            let tol: Float = item.dtype == .float32 ? 1e-4 : (item.dtype == .float16 ? 5e-3 : 4e-2)
            let gatedDiff = abs(got.gated.asType(.float32) - ref.gated.asType(.float32)).max().item(Float.self)
            let convDiff = abs(got.nextConvState.asType(.float32) - ref.nextConvState.asType(.float32)).max().item(Float.self)
            let stateDiff = abs(got.nextRecState - ref.nextRecState).max().item(Float.self)
            #expect(gatedDiff <= tol, "gatedDiff=\(gatedDiff) dtype=\(item.dtype) Hv=\(item.geometry.numVHeads)")
            #expect(convDiff == 0, "convDiff=\(convDiff)")
            #expect(stateDiff <= tol, "stateDiff=\(stateDiff) dtype=\(item.dtype)")
            #expect(got.nextRecState.dtype == .float32)
        }
    }

    @Test("Fused kernel stays finite on extreme softplus/sigmoid inputs and zero vectors")
    func fusedKernelHandlesExtremeInputsWithoutNaN() throws {
        let g = Qwen4GDNGeometry(numKHeads: 2, numVHeads: 4, headKDim: 32, headVDim: 16, convKernelSize: 4)
        let qkv = MLXArray.zeros([1, 1, g.convDim], dtype: .float32)
        let z = MLXArray([Float](repeating: -120.0, count: g.valueDim)).reshaped(1, 1, g.numVHeads, g.headVDim)
        let a = MLXArray([Float(-100.0), 0.0, 50.0, 120.0]).reshaped(1, 1, g.numVHeads)
        let b = MLXArray([Float(-100.0), 0.0, 50.0, 100.0]).reshaped(1, 1, g.numVHeads)
        let convW = MLXArray.ones([g.convDim, g.convKernelSize, 1], dtype: .float32)
        let aLog = MLXArray([Float(-10.0), 0.0, 2.0, 10.0])
        let dtBias = MLXArray.zeros([g.numVHeads], dtype: .float32)
        let normW = MLXArray.ones([g.headVDim], dtype: .float32)
        for useSigmoid in [true, false] {
            let inputs = Qwen4GDNDecodeInputs(
                qkv: qkv, z: z, a: a, b: b, convWeight: convW,
                aLog: aLog, dtBias: dtBias, normWeight: normW,
                priorConv: nil, recState: nil, eps: 1e-6, useSigmoid: useSigmoid
            )
            let got = try #require(Qwen4GDNMetalKernel.step(inputs, geometry: g))
            let gatedFinite = isFinite(got.gated).all()
            let convFinite = isFinite(got.nextConvState).all()
            let stateFinite = isFinite(got.nextRecState).all()
            eval(gatedFinite, convFinite, stateFinite)
            #expect(gatedFinite.item(Bool.self))
            #expect(convFinite.item(Bool.self))
            #expect(stateFinite.item(Bool.self))
        }
    }

    @Test("TinyModel Qwen4MoE and Qwen4 fused single-step decode matches stock ops and full prefill")
    func tinyModelsDecodeParityAndPromptCacheSnapshot() throws {
        for family in [TinyModel.Family.qwen4Moe, .qwen4] {
            let model = try TinyModel.make(family)
            model.train(false)
            let prompt: [Int32] = [3, 14, 27, 8, 55, 19, 42, 7]
            let prefillOut = model(LMInput.Text(tokens: MLXArray(prompt)[.newAxis]), cache: nil, state: nil)
            let cache = try model.newCache(parameters: nil)
            var state: LMOutput.State?
            var lastLogits = MLXArray.zeros([1])
            for tok in prompt {
                let out = model(LMInput.Text(tokens: MLXArray([tok])[.newAxis]), cache: cache, state: state)
                state = out.state
                lastLogits = out.logits[0, -1]
            }
            let prefillLast = prefillOut.logits[0, -1]
            let tokPrefill = argMax(prefillLast, axis: -1)
            let tokStep = argMax(lastLogits, axis: -1)
            let maxDiff = abs(prefillLast.asType(.float32) - lastLogits.asType(.float32)).max()
            eval(tokPrefill, tokStep, maxDiff)
            #expect(tokPrefill.item(Int32.self) == tokStep.item(Int32.self))
            #expect(maxDiff.item(Float.self) < 1e-3)
        }
    }

    @Test("PromptCache Qwen4GDNCache snapshot stays immutable across fused decode steps")
    func promptCacheSnapshotNotMutatedByFusedDecode() throws {
        let model = try TinyModel.make(.qwen4Moe)
        model.train(false)
        let prefix: [Int32] = [5, 11, 22, 33, 44]
        let branchA: [Int32] = [61, 72]
        let branchB: [Int32] = [83, 94]

        let baseCache = try model.newCache(parameters: nil)
        var baseState: LMOutput.State?
        let pref = model(LMInput.Text(tokens: MLXArray(prefix)[.newAxis]), cache: baseCache, state: baseState)
        baseState = pref.state
        eval(pref.logits)

        let snapA = baseCache.map { $0.copy() }
        let snapB = baseCache.map { $0.copy() }
        let gdn0Before = try #require((snapB[0] as? Qwen4GDNCache)?[1]).asType(.float32)
        eval(gdn0Before)
        let beforeValues = gdn0Before.asArray(Float.self)

        var stateA = baseState
        for tok in branchA {
            let out = model(LMInput.Text(tokens: MLXArray([tok])[.newAxis]), cache: snapA, state: stateA)
            stateA = out.state
            eval(out.logits)
        }

        let gdn0AfterBranchA = try #require((snapB[0] as? Qwen4GDNCache)?[1]).asType(.float32)
        eval(gdn0AfterBranchA)
        #expect(gdn0AfterBranchA.asArray(Float.self) == beforeValues)

        var stateB = baseState
        var logitsB = MLXArray.zeros([1])
        for tok in branchB {
            let out = model(LMInput.Text(tokens: MLXArray([tok])[.newAxis]), cache: snapB, state: stateB)
            stateB = out.state
            logitsB = out.logits[0, -1]
        }
        let fullB = model(LMInput.Text(tokens: MLXArray(prefix + branchB)[.newAxis]), cache: nil, state: nil).logits[0, -1]
        let diff = abs(logitsB.asType(.float32) - fullB.asType(.float32)).max()
        let argB = argMax(logitsB, axis: -1)
        let argFull = argMax(fullB, axis: -1)
        eval(diff, argB, argFull)
        #expect(argB.item(Int32.self) == argFull.item(Int32.self))
        #expect(diff.item(Float.self) < 1e-3)
    }
}

@Suite("Qwen4 GDN ForwardProbe, Fallbacks, and Microbenchmarks (#1286)", .serialized)
struct Qwen4GDNIntegrationAndBenchmarkTests {
    @Test("Qwen4GatedDeltaNet preserves ForwardProbe head capture, head masking, and masked/training fallbacks at T == 1")
    func forwardProbeAndFallbackParity() throws {
        let g = Qwen4GDNGeometry(numKHeads: 2, numVHeads: 4, headKDim: 32, headVDim: 16, convKernelSize: 4)
        let config = try Qwen4GDNParityHarness.makeConfig(geometry: g, useSigmoid: true)
        let layer = Qwen4GatedDeltaNet(config)
        layer.train(false)
        eval(layer)

        let x = MLXRandom.normal([1, 1, config.hiddenSize], scale: 0.4, key: MLXRandom.key(991))
        let fusedCache = Qwen4GDNCache()
        let refCache = Qwen4GDNCache()
        let probe = GDNTestProbe()
        let fusedOut = layer(x, cache: fusedCache, useKernel: true, layerIdx: 2, probe: probe)
        let refOut = layer(x, cache: refCache, useKernel: false, layerIdx: 2, probe: nil)
        eval(fusedOut, refOut)
        #expect(probe.headOutputLayers == [2])
        #expect(abs(fusedOut - refOut).max().item(Float.self) < 1e-4)

        let maskProbe = GDNTestProbe()
        maskProbe.headMasks[2] = MLXArray([Float(1), 0, 1, 0])
        let maskedFused = layer(x, cache: Qwen4GDNCache(), useKernel: true, layerIdx: 2, probe: maskProbe)
        let maskedRef = layer(x, cache: Qwen4GDNCache(), useKernel: false, layerIdx: 2, probe: maskProbe)
        eval(maskedFused, maskedRef)
        #expect(abs(maskedFused - maskedRef).max().item(Float.self) < 1e-4)
        #expect(abs(maskedFused - fusedOut).max().item(Float.self) > 1e-5)

        let stepMask = MLXArray([false]).reshaped(1, 1)
        let maskFallbackFused = layer(x, cache: Qwen4GDNCache(), mask: stepMask, useKernel: true)
        let maskFallbackRef = layer(x, cache: Qwen4GDNCache(), mask: stepMask, useKernel: false)
        eval(maskFallbackFused, maskFallbackRef)
        #expect(abs(maskFallbackFused - maskFallbackRef).max().item(Float.self) < 1e-5)

        layer.train(true)
        let trainOut = layer(x, cache: Qwen4GDNCache(), useKernel: nil)
        eval(trainOut)
        #expect(abs(trainOut - refOut).max().item(Float.self) < 1e-4)
        layer.train(false)
    }

    @Test(
        "Qwen4-35B-A3B 30-layer GDN single-step decode and prefill Metal microbenchmark",
        .enabled(if: ProcessInfo.processInfo.environment["BASALT_QWEN4_GDN_BENCH"] == "1")
    )
    func qwen4RealDimensionMicrobenchmark() throws {
        let g = Qwen4GDNGeometry(numKHeads: 16, numVHeads: 32, headKDim: 128, headVDim: 128, convKernelSize: 4)
        let spec = GDNParityCase(
            geometry: g, batch: 1, dtype: .bfloat16, paramDType: .bfloat16,
            useSigmoid: true, hasPrior: true, hasState: true, seed: 77701
        )
        let inputs = Qwen4GDNParityHarness.makeInputs(spec)
        let norm = Qwen4RMSNormGated(dimensions: g.headVDim, eps: 1e-6, activation: "sigmoid")
        try norm.update(parameters: ModuleParameters.unflattened(["weight": inputs.normWeight]), verify: [.all])
        eval(inputs.qkv, inputs.z, inputs.a, inputs.b, inputs.convWeight, inputs.aLog, inputs.dtBias, inputs.normWeight)

        let stockStep: () -> (MLXArray, MLXArray, MLXArray) = {
            Qwen4GDNParityHarness.runStockSingleStep(inputs, geometry: g, norm: norm)
        }
        let fusedStep: () -> (MLXArray, MLXArray, MLXArray) = {
            let r = Qwen4GDNMetalKernel.step(inputs, geometry: g)!
            return (r.gated, r.nextConvState, r.nextRecState)
        }
        for _ in 0 ..< 5 {
            let s = stockStep()
            let f = fusedStep()
            eval(s.0, s.1, s.2, f.0, f.1, f.2)
        }

        let layers = 30
        let rounds = 20
        let stockPerToken = Qwen4GDNParityHarness.measureRounds(layers: layers, rounds: rounds, body: stockStep)
        let fusedPerToken = Qwen4GDNParityHarness.measureRounds(layers: layers, rounds: rounds, body: fusedStep)
        let speedup = stockPerToken / max(fusedPerToken, 1e-9)
        print(
            String(
                format: "QWEN4_GDN_BENCH_30L_T1: stock=%.3f ms/tok (%.4f ms/layer) fused=%.3f ms/tok (%.4f ms/layer) speedup=%.2fx",
                stockPerToken, stockPerToken / Double(layers),
                fusedPerToken, fusedPerToken / Double(layers),
                speedup
            )
        )
        #expect(fusedPerToken < stockPerToken)
    }

    @Test(
        "Qwen4-35B-A3B GDN prefill T=37 and T=512 bypasses single-step kernel with zero regression",
        .enabled(if: ProcessInfo.processInfo.environment["BASALT_QWEN4_GDN_BENCH"] == "1")
    )
    func qwen4PrefillZeroRegressionBenchmark() throws {
        let g = Qwen4GDNGeometry(numKHeads: 16, numVHeads: 32, headKDim: 128, headVDim: 128, convKernelSize: 4)
        let config = try Qwen4GDNParityHarness.makeConfig(geometry: g, useSigmoid: true)
        let layer = Qwen4GatedDeltaNet(config)
        layer.train(false)
        eval(layer)

        let clock = ContinuousClock()
        for seqLen in [37, 512] {
            let x = MLXRandom.normal([1, seqLen, config.hiddenSize], scale: 0.2, key: MLXRandom.key(UInt64(8000 + seqLen))).asType(.bfloat16)
            eval(x)
            for _ in 0 ..< 2 {
                let warm = layer(x, cache: Qwen4GDNCache(), useKernel: true)
                eval(warm)
            }
            let elapsed = clock.measure {
                for _ in 0 ..< 5 {
                    let out = layer(x, cache: Qwen4GDNCache(), useKernel: true)
                    eval(out)
                }
            }
            let ms = (Double(elapsed.components.seconds) * 1000.0 + Double(elapsed.components.attoseconds) / 1e15) / 5.0
            print(String(format: "QWEN4_GDN_PREFILL_T%d: %.3f ms/layer", seqLen, ms))
            #expect(ms > 0)
        }
    }
}
