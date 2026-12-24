import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("MACaQ fused MoE and head-parallel Mamba-2 SSM decode parity (#1692)", .serialized)
struct FusedMamba2SSMDecodeKernelTests {
    private struct MACaQSwitchFixtureSpec {
        let experts: Int
        let outDim: Int
        let inDim: Int
        let bits: Int
        let hadamardBlock: Int
        let perExpertPreScale: Bool
        let withBias: Bool
        let dtype: DType
        let seed: UInt64
    }

    private static func makeMACaQSwitch(_ fixture: MACaQSwitchFixtureSpec) throws -> MACaQSwitchLinear {
        let denseW = (MLXRandom.normal(
            [fixture.experts, fixture.outDim, fixture.inDim],
            key: MLXRandom.key(fixture.seed)
        ) * 0.2).asType(fixture.dtype)
        let (wq, scales, qbiases) = MLX.quantized(denseW, groupSize: 64, bits: fixture.bits, mode: .affine)
        let preShape = fixture.perExpertPreScale ? [fixture.experts, fixture.inDim] : [fixture.inDim]
        let preScale = MLXRandom.uniform(
            low: 0.5, high: 1.5, preShape, key: MLXRandom.key(fixture.seed + 1)
        ).asType(fixture.dtype)
        let bias: MLXArray? = fixture.withBias
            ? (MLXRandom.normal([fixture.experts, fixture.outDim], key: MLXRandom.key(fixture.seed + 2)) * 0.05)
                .asType(fixture.dtype)
            : nil
        var spec = MACaQLayerSpec(
            bits: fixture.bits, groupSize: 64, mode: .affine, hadamardBlock: fixture.hadamardBlock
        )
        spec.perExpertPreScale = fixture.perExpertPreScale
        spec.hasBias = fixture.withBias
        return MACaQSwitchLinear(
            geometry: MACaQSwitchGeometry(experts: fixture.experts, outputs: fixture.outDim, inputs: fixture.inDim),
            packed: MACaQPackedWeights(weight: wq, scales: scales, biases: qbiases),
            bias: bias,
            preScale: preScale,
            spec: spec
        )
    }

    @Test("MACaQ fc1ReLU2 with hadamardBlock=64 and preScale matches MACaQSwitchLinear across dtypes, bits, and preScale layouts", arguments: [DType.float32, .float16, .bfloat16])
    func macaqFC1ReLU2Parity(dtype: DType) throws {
        guard Device.defaultDevice() == .gpu else { return }
        for bits in [4, 8] {
            for perExpert in [false, true] {
                for withBias in [false, true] {
                    let seed = UInt64(bits * 100 + (perExpert ? 10 : 0) + (withBias ? 1 : 0))
                    let layer = try Self.makeMACaQSwitch(MACaQSwitchFixtureSpec(
                        experts: 4, outDim: 33, inDim: 128, bits: bits,
                        hadamardBlock: 64, perExpertPreScale: perExpert, withBias: withBias,
                        dtype: dtype, seed: seed
                    ))
                    let x = (MLXRandom.normal([1, 2, 1, 1, 128], key: MLXRandom.key(seed + 50)) * 0.5).asType(dtype)
                    let indices = MLXArray([Int32(0), 3, 2, -1]).reshaped(1, 2, 2)
                    let fused = try #require(NemotronReLU2SwitchMLP.fusedFC1ReLU2(layer, x: x, indices: indices))
                    let raw = layer(x, indices, sortedIndices: false)
                    let expected = square(maximum(raw, MLXArray(0, dtype: raw.dtype)))
                    eval(fused, expected)
                    let maxDiff = MLX.abs(fused.asType(.float32) - expected.asType(.float32)).max().item(Float.self)
                    let refScale = max(Float(1.0), MLX.abs(expected.asType(.float32)).max().item(Float.self))
                    let tol: Float = dtype == .float32 ? 1e-4 : (dtype == .float16 ? 2e-3 * refScale : 2e-2 * refScale)
                    #expect(maxDiff <= tol)
                    #expect(fused[0, 1, 1, 0, 0].asType(.float32).item(Float.self) == 0.0)
                }
            }
        }
    }

    @Test("MACaQ fc1ReLU2 handles hadamardBlock=32, DJ-12 small buffers, CPU fallback, and switch MLP cache invalidation")
    func macaqFC1EdgeCasesAndCacheInvalidation() throws {
        let layer = try Self.makeMACaQSwitch(MACaQSwitchFixtureSpec(
            experts: 2, outDim: 1, inDim: 64, bits: 4,
            hadamardBlock: 32, perExpertPreScale: true, withBias: true,
            dtype: .float32, seed: 910
        ))
        let params = layer.parameters()
        guard case .value(let weight)? = params["weight"],
              case .value(let bias)? = params["bias"]
        else {
            Issue.record("Missing MACaQSwitchLinear parameters")
            return
        }
        #expect(layer.scales.size < 8)
        #expect(bias.size < 8)
        let x = MLXRandom.normal([1, 1, 1, 64], key: MLXRandom.key(911)).asType(.float32)
        let indices = MLXArray([Int32(1), -1]).reshaped(1, 2)
        if Device.defaultDevice() == .gpu {
            let fused = try #require(NemotronReLU2SwitchMLP.fusedFC1ReLU2(layer, x: x, indices: indices))
            let raw = layer(x, indices, sortedIndices: false)
            let expected = square(maximum(raw, MLXArray(0, dtype: raw.dtype)))
            eval(fused, expected)
            #expect(MLX.abs(fused - expected).max().item(Float.self) <= 1e-3)
        }
        let weights = MoEReLU2QuantWeights(
            weight: weight, scales: layer.scales, biases: try #require(layer.biases),
            bias: bias, groupSize: 64, bits: 4
        )
        let req = MoEReLU2FC1Request(
            x: x, weights: weights, indices: indices,
            transform: MoEReLU2PreTransform(preScale: layer.preScale, hadamardBlock: 32)
        )
        let cpuOut = Device.withDefaultDevice(.cpu) { FusedMoEReLU2Kernel.fc1ReLU2(req, useMetal: true) }
        let cpuRef = FusedMoEReLU2Kernel.referenceFC1ReLU2(req)
        eval(cpuOut, cpuRef)
        #expect(MLX.abs(cpuOut - cpuRef).max().item(Float.self) <= 1e-4)

        let mlp = NemotronReLU2SwitchMLP(inputDims: 64, hiddenDims: 64, numExperts: 4, bias: false)
        quantize(model: mlp, groupSize: 64, bits: 4, mode: .affine)
        mlp.train(false)
        let input = MLXRandom.normal([1, 1, 64], key: MLXRandom.key(912)).asType(.float32)
        let route = MLXArray([Int32(0), 2]).reshaped(1, 1, 2)
        eval(mlp(input, route))
        let replacement = try Self.makeMACaQSwitch(MACaQSwitchFixtureSpec(
            experts: 4, outDim: 64, inDim: 64, bits: 4,
            hadamardBlock: 64, perExpertPreScale: false, withBias: false,
            dtype: .float32, seed: 950
        ))
        try mlp.updateModule(key: "fc1", replacement)
        let updated = mlp(input, route)
        mlp.allowFusedKernels = false
        let updatedRef = mlp(input, route)
        eval(updated, updatedRef)
        #expect(MLX.abs(updated - updatedRef).max().item(Float.self) <= 1e-3)
    }

    @Test("NemotronLatentMoEMixer with moeLatentSize enables fusedDownReduce before fc2LatentProj with TinyModel parity (#228)")
    func latentMoEFusedDownReduceParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let model = try TinyModel.makeNemotronCascade3(seed: 16922, pattern: "ME*E", nRoutedExperts: 8, expertWidth: 64)
        let mixer = NemotronLatentMoEMixer(model.configuration, moeLatentSize: 64)
        let macFC1 = try Self.makeMACaQSwitch(MACaQSwitchFixtureSpec(
            experts: 8, outDim: 64, inDim: 64, bits: 4,
            hadamardBlock: 64, perExpertPreScale: true, withBias: false,
            dtype: .float32, seed: 16923
        ))
        let macFC2 = try Self.makeMACaQSwitch(MACaQSwitchFixtureSpec(
            experts: 8, outDim: 64, inDim: 64, bits: 4,
            hadamardBlock: 64, perExpertPreScale: true, withBias: false,
            dtype: .float32, seed: 16928
        ))
        quantize(model: model, groupSize: 64, bits: 4, mode: .affine)
        quantize(model: mixer, groupSize: 64, bits: 4, mode: .affine)
        try mixer.switchMLP.updateModule(key: "fc1", macFC1)
        try mixer.switchMLP.updateModule(key: "fc2", macFC2)
        model.train(false)
        mixer.train(false)
        eval(model, mixer)

        let (embed, lmHead) = try #require(model.targetEmbeddingAndHead)
        let x = MLXRandom.normal([1, 1, 64], key: MLXRandom.key(16930)).asType(.float32)
        let routed = mixer.gate(x)
        let latentProj = try #require(mixer.fc2LatentProj)
        let latentIn = mixer.fc1LatentProj.map { $0(x) } ?? x
        let fusedLatent = try #require(
            mixer.switchMLP.fusedDownReduce(latentIn, indices: routed.indices, routerWeights: routed.weights)
        )
        let manualOut = latentProj(fusedLatent) + (mixer.sharedExperts.map { $0(x) } ?? MLXArray(0))
        mixer.switchMLP.allowFusedKernels = true
        let fusedOut = mixer(x)
        mixer.switchMLP.allowFusedKernels = false
        let stockOut = mixer(x)
        mixer.switchMLP.allowFusedKernels = true

        let fusedLogits = (lmHead.map { $0(fusedOut) } ?? embed.asLinear(fusedOut)).asType(.float32)
        let stockLogits = (lmHead.map { $0(stockOut) } ?? embed.asLinear(stockOut)).asType(.float32)
        let manualLogits = (lmHead.map { $0(manualOut) } ?? embed.asLinear(manualOut)).asType(.float32)
        eval(fusedLogits, stockLogits, manualLogits)
        #expect(MLX.abs(fusedLogits - manualLogits).max().item(Float.self) <= 1e-4)
        #expect(MLX.abs(fusedLogits - stockLogits).max().item(Float.self) <= 1e-3)
        #expect(fusedLogits[0, -1].argMax().item(Int32.self) == stockLogits[0, -1].argMax().item(Int32.self))
    }
}

extension FusedMamba2SSMDecodeKernelTests {
    @Test("Head-parallel FusedMamba2SSMDecodeKernel matches stock FP32 ssmUpdate with >=64 threadgroups", arguments: [64, 128])
    func mamba2SSMDecodeMatchesStockSSMUpdate(numHeads: Int) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let batch = 1
        let headDim = 64
        let stateSize = 128
        let numGroups = 8
        let geo = FusedMamba2SSMDecodeKernel.dispatchGeometry(batch: batch, numHeads: numHeads, headDim: headDim)
        #expect(geo.totalThreadgroups >= 64)
        let timeStepLimit: (Float, Float) = (0.01, 2.5)
        let geometry = Mamba2SSMGeometryConfig(
            numHeads: numHeads, headDim: headDim, numGroups: numGroups, ssmStateSize: stateSize
        )
        for dtype in [DType.float32, .float16, .bfloat16] {
            let baseKey = UInt64(numHeads * 100)
            let x = (MLXRandom.normal([batch, 1, numHeads, headDim], key: MLXRandom.key(baseKey + 1)) * 0.1).asType(dtype)
            let aLog = MLXRandom.uniform(low: -2.0, high: 0.5, [numHeads], key: MLXRandom.key(baseKey + 2)).asType(dtype)
            let b = (MLXRandom.normal([batch, 1, numGroups, stateSize], key: MLXRandom.key(baseKey + 3)) * 0.1).asType(dtype)
            let c = (MLXRandom.normal([batch, 1, numGroups, stateSize], key: MLXRandom.key(baseKey + 4)) * 0.1).asType(dtype)
            let d = MLXRandom.uniform(low: 0.5, high: 1.5, [numHeads], key: MLXRandom.key(baseKey + 5)).asType(dtype)
            let dt = MLXRandom.uniform(low: -1.5, high: 1.5, [batch, 1, numHeads], key: MLXRandom.key(baseKey + 6)).asType(dtype)
            let dtBias = MLXRandom.uniform(low: -1.0, high: 1.0, [numHeads], key: MLXRandom.key(baseKey + 7)).asType(dtype)
            let state = (MLXRandom.normal([batch, numHeads, headDim, stateSize], key: MLXRandom.key(baseKey + 8)) * 0.1).asType(dtype)

            let weights = NemotronMambaSSMWeights(
                parameters: Mamba2SSMParameters(
                    aLog: aLog, d: d, dtBias: dtBias, timeStepLimit: timeStepLimit.0 ... timeStepLimit.1
                ),
                geometry: geometry
            )
            let step = NemotronMambaSSMStepInput(hiddenStates: x, b: b, c: c, dt: dt, state: state)
            let fused = NemotronLightningModel.fusedMamba2SSMDecode(step, weights: weights, useMetal: true)
            let stock = ssmUpdate(
                hiddenStates: x.asType(.float32), ALog: aLog.asType(.float32),
                B: b.asType(.float32), C: c.asType(.float32), D: d.asType(.float32),
                dt: dt.asType(.float32), dtBias: dtBias.asType(.float32),
                state: state.asType(.float32), timeStepLimit: timeStepLimit
            )
            eval(fused.output, fused.nextState, stock.0, stock.1)
            let outDiff = MLX.abs(fused.output.asType(.float32) - stock.0).max().item(Float.self)
            let stateDiff = MLX.abs(fused.nextState.asType(.float32) - stock.1).max().item(Float.self)
            let tol: Float = dtype == .float32 ? 1e-4 : (dtype == .float16 ? 1e-3 : 1e-2)
            #expect(outDiff <= tol)
            #expect(stateDiff <= tol)
        }
    }

    @Test("FusedMamba2SSMDecodeKernel gated RMSNorm matches reference across dtypes on odd shapes and DJ-12 small buffers", arguments: [DType.float32, .float16, .bfloat16])
    func mamba2SSMGatedRMSNormParity(dtype: DType) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let batch = 2
        let numHeads = 6
        let headDim = 17
        let stateSize = 33
        let numGroups = 3
        let intermediate = numHeads * headDim
        let dt = MLXArray([Float(-100.0), 100.0, 0.0, -0.5, 0.5, 1.0, -50.0, 50.0, -0.2, 0.3, 0.8, -1.2])
            .reshaped(batch, 1, numHeads).asType(dtype)
        let req = Mamba2SSMDecodeRequest(
            step: Mamba2SSMStep(
                hiddenStates: (MLXRandom.normal([batch, 1, numHeads, headDim], key: MLXRandom.key(41)) * 0.2).asType(dtype),
                b: (MLXRandom.normal([batch, 1, numGroups, stateSize], key: MLXRandom.key(43)) * 0.2).asType(dtype),
                c: (MLXRandom.normal([batch, 1, numGroups, stateSize], key: MLXRandom.key(44)) * 0.2).asType(dtype),
                dt: dt,
                state: (MLXRandom.normal([batch, numHeads, headDim, stateSize], key: MLXRandom.key(46)) * 0.2).asType(dtype),
                gate: (MLXRandom.normal([batch, 1, intermediate], key: MLXRandom.key(47)) * 0.5).asType(dtype)
            ),
            parameters: Mamba2SSMParameters(
                aLog: MLXRandom.uniform(low: -1.5, high: 0.2, [numHeads], key: MLXRandom.key(42)).asType(dtype),
                d: MLXRandom.uniform(low: 0.2, high: 1.0, [numHeads], key: MLXRandom.key(45)).asType(dtype),
                dtBias: MLXArray([Float(0.1), -0.2, 0.3, -0.4, 0.5, -0.6]).asType(dtype),
                timeStepLimit: 0.05 ... 1.25,
                norm: Mamba2SSMGroupNorm(
                    weight: MLXRandom.uniform(low: 0.5, high: 1.5, [intermediate], key: MLXRandom.key(48)).asType(dtype),
                    eps: 1e-5
                )
            )
        )
        #expect(FusedMamba2SSMDecodeKernel.supports(req))
        let fused = FusedMamba2SSMDecodeKernel.decode(req, useMetal: true)
        let ref = FusedMamba2SSMDecodeKernel.referenceDecode(req)
        eval(fused.output, fused.nextState, ref.output, ref.nextState)
        #expect(MLX.isFinite(fused.output).all().item(Bool.self))
        #expect(MLX.isFinite(fused.nextState).all().item(Bool.self))
        let tol: Float = dtype == .bfloat16 ? 1e-2 : 1e-3
        #expect(MLX.abs(fused.output.asType(.float32) - ref.output.asType(.float32)).max().item(Float.self) <= tol)
        #expect(MLX.abs(fused.nextState.asType(.float32) - ref.nextState.asType(.float32)).max().item(Float.self) <= tol)
    }

    @Test("FusedMamba2SSMDecodeKernel guards zero rows, prefill seqLen>1, and CPU fallback")
    func mamba2SSMEdgeGuardsAndFallback() throws {
        let numHeads = 4
        let headDim = 16
        let stateSize = 16
        let numGroups = 2
        let intermediate = numHeads * headDim
        let params = Mamba2SSMParameters(
            aLog: MLXArray.zeros([numHeads], dtype: .float32),
            d: MLXArray.ones([numHeads], dtype: .float32),
            dtBias: MLXArray([Float(0.1), -0.1, 0.2, -0.2]),
            timeStepLimit: 0.01 ... 2.0,
            norm: Mamba2SSMGroupNorm(weight: MLXArray.ones([intermediate], dtype: .float32), eps: 1e-5)
        )
        let zeroReq = Mamba2SSMDecodeRequest(
            step: Mamba2SSMStep(
                hiddenStates: MLXArray.zeros([1, 1, numHeads, headDim], dtype: .float32),
                b: MLXArray.zeros([1, 1, numGroups, stateSize], dtype: .float32),
                c: MLXArray.zeros([1, 1, numGroups, stateSize], dtype: .float32),
                dt: MLXArray.zeros([1, 1, numHeads], dtype: .float32),
                state: MLXArray.zeros([1, numHeads, headDim, stateSize], dtype: .float32),
                gate: MLXArray.zeros([1, 1, intermediate], dtype: .float32)
            ),
            parameters: params
        )
        let zeroOut = FusedMamba2SSMDecodeKernel.decode(zeroReq, useMetal: true)
        let cpuOut = Device.withDefaultDevice(.cpu) { FusedMamba2SSMDecodeKernel.decode(zeroReq, useMetal: true) }
        eval(zeroOut.output, cpuOut.output)
        #expect(MLX.isFinite(zeroOut.output).all().item(Bool.self))
        #expect(MLX.abs(cpuOut.output).max().item(Float.self) == 0.0)

        let prefillReq = Mamba2SSMDecodeRequest(
            step: Mamba2SSMStep(
                hiddenStates: MLXArray.zeros([1, 2, numHeads, headDim], dtype: .float32),
                b: MLXArray.zeros([1, 2, numGroups, stateSize], dtype: .float32),
                c: MLXArray.zeros([1, 2, numGroups, stateSize], dtype: .float32),
                dt: MLXArray.zeros([1, 2, numHeads], dtype: .float32),
                state: MLXArray.zeros([1, numHeads, headDim, stateSize], dtype: .float32)
            ),
            parameters: params
        )
        #expect(!FusedMamba2SSMDecodeKernel.supports(prefillReq))
    }
}
