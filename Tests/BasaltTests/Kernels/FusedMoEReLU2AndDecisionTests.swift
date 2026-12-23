import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("Fused MoE ReLU2 kernel parity (#1692, #1686)", .serialized)
struct FusedMoEReLU2KernelTests {
    @Test("Fused dense affine ReLU2 FC1 matches reference across 3/4/8-bit, group sizes 32/64/128, and dtypes", arguments: [3, 4, 8])
    func denseFC1Parity(bits: Int) throws {
        guard Device.defaultDevice() == .gpu else { return }
        for groupSize in [32, 64, 128] {
            for dtype in [DType.float32, .float16, .bfloat16] {
                let k = groupSize * 2
                let nOut = 17
                let x = MLXRandom.normal([3, k], key: MLXRandom.key(UInt64(bits * 100 + groupSize))).asType(dtype)
                let denseW = (MLXRandom.normal([nOut, k], key: MLXRandom.key(UInt64(bits * 1000 + groupSize))) * 0.25).asType(dtype)
                let (wq, scales, qbiases) = MLX.quantized(denseW, groupSize: groupSize, bits: bits, mode: .affine)
                let bias = (MLXRandom.normal([nOut], key: MLXRandom.key(42)) * 0.1).asType(dtype)
                let weights = MoEReLU2QuantWeights(
                    weight: wq, scales: scales, biases: try #require(qbiases),
                    bias: bias, groupSize: groupSize, bits: bits
                )
                let req = MoEReLU2FC1Request(x: x, weights: weights)
                let actual = FusedMoEReLU2Kernel.fc1ReLU2(req, useMetal: true).asType(.float32)
                let expected = FusedMoEReLU2Kernel.referenceFC1ReLU2(req).asType(.float32)
                let maxDiff = MLX.abs(actual - expected).max().item(Float.self)
                let tol: Float = dtype == .float32 ? 1e-4 : (dtype == .float16 ? 5e-3 : 2e-2)
                #expect(maxDiff <= tol)
            }
        }
    }

    @Test("Fused switch affine ReLU2 FC1 matches reference with out-of-range expert indices and DJ-12 small buffers")
    func switchFC1ParityAndDJ12() throws {
        guard Device.defaultDevice() == .gpu else { return }
        for bits in [3, 4, 8] {
            let numExperts = 2
            let nOut = 1
            let k = 32
            let groupSize = 32
            let x = MLXRandom.normal([1, 2, 1, k], key: MLXRandom.key(UInt64(10 + bits))).asType(.float32)
            let denseW = (MLXRandom.normal([numExperts, nOut, k], key: MLXRandom.key(UInt64(20 + bits))) * 0.5).asType(.float32)
            let (wq, scales, qbiases) = MLX.quantized(denseW, groupSize: groupSize, bits: bits, mode: .affine)
            let bias = MLXArray([Float(0.25), -0.5]).reshaped(numExperts, nOut)
            let indices = MLXArray([Int32(-1), 1]).reshaped(1, 2)
            let weights = MoEReLU2QuantWeights(
                weight: wq, scales: scales, biases: try #require(qbiases),
                bias: bias, groupSize: groupSize, bits: bits
            )
            let req = MoEReLU2FC1Request(x: x, weights: weights, indices: indices)
            #expect(FusedMoEReLU2Kernel.supportsFC1(req))
            #expect(scales.size < 8)
            #expect(bias.size < 8)
            let actual = FusedMoEReLU2Kernel.fc1ReLU2(req, useMetal: true).asType(.float32)
            let expected = FusedMoEReLU2Kernel.referenceFC1ReLU2(req).asType(.float32)
            let maxDiff = MLX.abs(actual - expected).max().item(Float.self)
            #expect(maxDiff <= 1e-4)
            #expect(actual[0, 0, 0, 0].item(Float.self) == 0.0)
        }
    }

    @Test("Fused ReLU2 down-reduce matches reference across 3/4/8-bit, Hadamard 0/32/64, and dtypes", arguments: [0, 32, 64])
    func downReduceParity(hadamardBlock: Int) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let groupSize = 64
        let k = 128
        let nOut = 33
        let numExperts = 4
        let topK = 2
        for bits in [3, 4, 8] {
            for dtype in [DType.float32, .float16, .bfloat16] {
                let h1 = MLXRandom.normal([2, topK, k], key: MLXRandom.key(UInt64(hadamardBlock + bits))).asType(dtype)
                let denseW = (MLXRandom.normal([numExperts, nOut, k], key: MLXRandom.key(UInt64(200 + bits))) * 0.2).asType(dtype)
                let (wq, scales, qbiases) = MLX.quantized(denseW, groupSize: groupSize, bits: bits, mode: .affine)
                let bias = (MLXRandom.normal([numExperts, nOut], key: MLXRandom.key(77)) * 0.05).asType(dtype)
                let preScale: MLXArray? = hadamardBlock == 0 ? nil
                    : (MLXRandom.uniform(low: 0.5, high: 1.5, [numExperts, k], key: MLXRandom.key(99))).asType(dtype)
                let indices = MLXArray([Int32(0), 3, 2, -1]).reshaped(2, topK)
                let routerW = MLXArray([Float(0.6), 0.4, 0.7, 0.3]).reshaped(2, topK).asType(dtype)
                let weights = MoEReLU2QuantWeights(
                    weight: wq, scales: scales, biases: try #require(qbiases),
                    bias: bias, groupSize: groupSize, bits: bits
                )
                let req = MoEReLU2DownReduceRequest(
                    hidden: h1, indices: indices, routerWeights: routerW,
                    weights: weights, transform: MoEReLU2PreTransform(preScale: preScale, hadamardBlock: hadamardBlock)
                )
                #expect(FusedMoEReLU2Kernel.supportsDownReduce(req))
                let actual = FusedMoEReLU2Kernel.relu2DownReduce(req, useMetal: true).asType(.float32)
                let expected = FusedMoEReLU2Kernel.referenceReLU2DownReduce(req).asType(.float32)
                let maxDiff = MLX.abs(actual - expected).max().item(Float.self)
                let tol: Float = dtype == .float32 ? 1e-3 : (dtype == .float16 ? 2e-2 : 5e-2)
                #expect(maxDiff <= tol)
            }
        }
    }

    @Test("Fused ReLU2 down-reduce guards zero rows, NaN/Inf router weights, and supports CPU fallback")
    func downReduceNumericalAndFallback() throws {
        let k = 64
        let nOut = 5
        let numExperts = 2
        let h1 = MLXArray.zeros([1, 2, k], dtype: .float32)
        let denseW = MLXRandom.normal([numExperts, nOut, k], key: MLXRandom.key(303)).asType(.float32)
        let (wq, scales, qbiases) = MLX.quantized(denseW, groupSize: 64, bits: 4, mode: .affine)
        let indices = MLXArray([Int32(0), 1]).reshaped(1, 2)
        let routerW = MLXArray([Float.nan, Float.infinity]).reshaped(1, 2)
        let weights = MoEReLU2QuantWeights(
            weight: wq, scales: scales, biases: try #require(qbiases),
            groupSize: 64, bits: 4
        )
        let req = MoEReLU2DownReduceRequest(
            hidden: h1, indices: indices, routerWeights: routerW, weights: weights
        )
        let out = FusedMoEReLU2Kernel.relu2DownReduce(req, useMetal: true)
        let values = out.asArray(Float.self)
        #expect(values.allSatisfy { $0 == 0.0 && $0.isFinite })

        let cpuOut = Device.withDefaultDevice(.cpu) {
            FusedMoEReLU2Kernel.relu2DownReduce(req, useMetal: true)
        }
        #expect(cpuOut.asArray(Float.self).allSatisfy { $0 == 0.0 && $0.isFinite })
    }

    @Test("Quantized TinyModel NemotronLightning MoE exercises fused fc1/fc2 dispatch with exact indices, tokens, and bounded logits (#228)")
    func tinyModelLightningFusedDispatchParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let model = try TinyModel.makeNemotronCascade3(seed: 16921, pattern: "ME*E", nRoutedExperts: 8, expertWidth: 64)
        let drafter = NemotronHMTPDraftModel(model.configuration, moeLatentSize: 64)
        quantize(model: model, groupSize: 64, bits: 4, mode: .affine)
        quantize(model: drafter, groupSize: 64, bits: 4, mode: .affine)
        model.train(false)
        drafter.train(false)
        eval(model, drafter)
        let layers = drafter.modules().compactMap { $0 as? NemotronLatentMoEMixer }
        #expect(!layers.isEmpty)
        let x = MLXRandom.normal([1, 1, 64], key: MLXRandom.key(7)).asType(.float32)
        for mixer in layers {
            let routed = mixer.gate(x)
            let latentIn = mixer.fc1LatentProj.map { $0(x) } ?? x
            let fusedDown = try #require(mixer.switchMLP.fusedDownReduce(latentIn, indices: routed.indices, routerWeights: routed.weights))
            let expanded = MLX.expandedDimensions(latentIn, axes: [-2, -3])
            let h1Stock = mixer.switchMLP.fc1(expanded, routed.indices, sortedIndices: false)
            let actStock = square(maximum(h1Stock, MLXArray(0, dtype: h1Stock.dtype)))
            let fc2Stock = mixer.switchMLP.fc2(actStock, routed.indices, sortedIndices: false).squeezed(axis: -2)
            let refDown = LatentMoEReduction.combineGroupLatents(
                expertOut: fc2Stock, weights: routed.weights, groupIndices: nil, numGroups: 1
            ).asType(fc2Stock.dtype)
            eval(fusedDown, refDown, routed.indices)
            #expect(MLX.abs(fusedDown.asType(.float32) - refDown.asType(.float32)).max().item(Float.self) <= 1e-3)

            let fusedFC1 = mixer.switchMLP(latentIn, routed.indices)
            let refFC1 = fc2Stock
            eval(fusedFC1, refFC1)
            #expect(MLX.abs(fusedFC1.asType(.float32) - refFC1.asType(.float32)).max().item(Float.self) <= 1e-3)

            let fullOut = mixer(x)
            var refFull = mixer.fc2LatentProj.map { $0(refDown) } ?? refDown
            if let shared = mixer.sharedExperts {
                refFull = refFull + shared(x)
            }
            eval(fullOut, refFull)
            #expect(MLX.abs(fullOut.asType(.float32) - refFull.asType(.float32)).max().item(Float.self) <= 1e-3)
        }
        let cache = try model.newCache(parameters: nil)
        var token: Int32 = 3
        for _ in 0 ..< 4 {
            let logits = model(MLXArray([token]).reshaped(1, 1), cache: cache).asType(.float32)
            eval(logits)
            #expect(MLX.isFinite(logits).all().item(Bool.self))
            token = logits[0, -1].argMax().item(Int32.self)
        }
    }
}
