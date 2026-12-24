import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("MACaQ fused MoE ReLU2 kernel parity (#1692)", .serialized)
struct NemotronMACaQFusedMoE1692Tests {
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

    @Test("FusedMoEReLU2Kernel rejects empty batch and empty sequence inputs cleanly")
    func emptyBatchAndSequenceRejected() throws {
        let layer = try Self.makeMACaQSwitch(MACaQSwitchFixtureSpec(
            experts: 2, outDim: 32, inDim: 128, bits: 4,
            hadamardBlock: 64, perExpertPreScale: false, withBias: false,
            dtype: .float32, seed: 16940
        ))
        let params = layer.parameters()
        guard case .value(let weight)? = params["weight"] else {
            Issue.record("Missing weight parameter")
            return
        }
        let weights = MoEReLU2QuantWeights(
            weight: weight, scales: layer.scales, biases: try #require(layer.biases),
            bias: nil, groupSize: 64, bits: 4
        )
        let emptyBatchFC1 = MoEReLU2FC1Request(
            x: MLXArray.zeros([0, 1, 1, 1, 128], dtype: .float32),
            weights: weights,
            indices: MLXArray.zeros([0, 1, 2], dtype: .int32)
        )
        let emptySeqFC1 = MoEReLU2FC1Request(
            x: MLXArray.zeros([1, 0, 1, 1, 128], dtype: .float32),
            weights: weights,
            indices: MLXArray.zeros([1, 0, 2], dtype: .int32)
        )
        #expect(!FusedMoEReLU2Kernel.supportsFC1(emptyBatchFC1))
        #expect(!FusedMoEReLU2Kernel.supportsFC1(emptySeqFC1))

        let emptyBatchDown = MoEReLU2DownReduceRequest(
            hidden: MLXArray.zeros([0, 1, 2, 128], dtype: .float32),
            indices: MLXArray.zeros([0, 1, 2], dtype: .int32),
            routerWeights: MLXArray.zeros([0, 1, 2], dtype: .float32),
            weights: weights,
            transform: .identity
        )
        let emptySeqDown = MoEReLU2DownReduceRequest(
            hidden: MLXArray.zeros([1, 0, 2, 128], dtype: .float32),
            indices: MLXArray.zeros([1, 0, 2], dtype: .int32),
            routerWeights: MLXArray.zeros([1, 0, 2], dtype: .float32),
            weights: weights,
            transform: .identity
        )
        #expect(!FusedMoEReLU2Kernel.supportsDownReduce(emptyBatchDown))
        #expect(!FusedMoEReLU2Kernel.supportsDownReduce(emptySeqDown))
    }
}

private extension NemotronMACaQFusedMoE1692Tests {
    struct MACaQSwitchFixtureSpec {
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

    static func makeMACaQSwitch(_ fixture: MACaQSwitchFixtureSpec) throws -> MACaQSwitchLinear {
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
}
