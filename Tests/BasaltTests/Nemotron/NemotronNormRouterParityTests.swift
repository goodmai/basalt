import Foundation
import MLX
import MLXLLM
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Nemotron fast gated RMSNorm and MoE router parity (#1692, #228)", .serialized)
struct NemotronNormRouterParityTests {
    private static func upstreamReferenceNorm(
        _ x: MLXArray,
        gate: MLXArray?,
        weight: MLXArray,
        groupSize: Int,
        eps: Float
    ) -> MLXArray {
        let dtype = x.dtype
        var states = x.asType(.float32)
        if let gate {
            states = states * silu(gate.asType(.float32))
        }
        let shape = states.shape
        var newShape = Array(shape.dropLast())
        newShape.append(-1)
        newShape.append(groupSize)
        let unflattened = states.reshaped(newShape)
        let identityWeight = MLXArray.ones([groupSize])
        let normed = MLXFast.rmsNorm(unflattened, weight: identityWeight, eps: eps)
        let flattened = normed.reshaped(shape)
        return (weight * flattened).asType(dtype)
    }

    private static func errorStats(_ got: MLXArray, _ ref: MLXArray) -> (maxAbs: Float, relErr: Float) {
        let g = got.asType(.float32)
        let r = ref.asType(.float32)
        let diff = abs(g - r)
        let maxAbs = diff.max().item(Float.self)
        let refScale = max(abs(r).max().item(Float.self), Float(1e-6))
        return (maxAbs, maxAbs / refScale)
    }

    @Test("Gated RMSNorm matches upstream identity-weight reference across FP32, BF16 and FP16", arguments: [DType.float32, .bfloat16, .float16])
    func gatedNormDTypeParity(dtype: DType) {
        let x = withRandomState(MLXRandom.RandomState(seed: 1692)) {
            MLXRandom.normal([2, 3, 512]).asType(dtype)
        }
        let gate = withRandomState(MLXRandom.RandomState(seed: 1693)) {
            MLXRandom.normal([2, 3, 512]).asType(dtype)
        }
        let weight = withRandomState(MLXRandom.RandomState(seed: 1694)) {
            MLXRandom.uniform(low: 0.5, high: 1.5, [512]).asType(.float32)
        }
        let groupSize = 64
        let eps: Float = 1e-5
        let tolAbs: Float = dtype == .float32 ? 1e-5 : 3e-2
        let tolRel: Float = dtype == .float32 ? 1e-5 : 1e-2

        let fusedWithGate = NemotronFastNorm.rmsNormGated(x, gate: gate, weight: weight, groupSize: groupSize, eps: eps)
        let refWithGate = Self.upstreamReferenceNorm(x, gate: gate, weight: weight, groupSize: groupSize, eps: eps)
        let statsWithGate = Self.errorStats(fusedWithGate, refWithGate)
        #expect(statsWithGate.maxAbs <= tolAbs)
        #expect(statsWithGate.relErr <= tolRel)

        let fusedNoGate = NemotronFastNorm.rmsNormGated(x, gate: nil, weight: weight, groupSize: groupSize, eps: eps)
        let refNoGate = Self.upstreamReferenceNorm(x, gate: nil, weight: weight, groupSize: groupSize, eps: eps)
        let statsNoGate = Self.errorStats(fusedNoGate, refNoGate)
        #expect(statsNoGate.maxAbs <= tolAbs)
        #expect(statsNoGate.relErr <= tolRel)
    }

    @Test("Gated RMSNorm handles Lightning 8-group 512-width shape and nil-weight reference fallback")
    func lightningShapeAndModuleParity() {
        let dims = 4096
        let groupSize = 512
        let eps: Float = 1e-5
        let module = NemotronFastRMSNormGated(dimensions: dims, eps: eps, groupSize: groupSize)
        let weight = withRandomState(MLXRandom.RandomState(seed: 1695)) {
            MLXRandom.uniform(low: 0.5, high: 1.5, [dims]).asType(.bfloat16)
        }
        module.update(parameters: ModuleParameters.unflattened(["weight": weight]))
        let x = withRandomState(MLXRandom.RandomState(seed: 1696)) {
            MLXRandom.normal([1, 4, dims]).asType(.bfloat16)
        }
        let gate = withRandomState(MLXRandom.RandomState(seed: 1697)) {
            MLXRandom.normal([1, 4, dims]).asType(.bfloat16)
        }
        let fused = module(x, gate: gate)
        let refNoOnes = module.referenceForward(x, gate: gate)
        let refUpstream = Self.upstreamReferenceNorm(x, gate: gate, weight: weight, groupSize: groupSize, eps: eps)
        #expect(Self.errorStats(fused, refUpstream).relErr <= 1e-2)
        #expect(Self.errorStats(refNoOnes, refUpstream).relErr <= 1e-2)
        let cpuOut = Device.withDefaultDevice(.cpu) {
            module(x, gate: gate)
        }
        #expect(Self.errorStats(cpuOut, refUpstream).relErr <= 1e-2)
    }

    @Test("Gated RMSNorm satisfies DJ-12 small constant buffers, odd shapes and zero/extreme stability")
    func normSmallBuffersOddShapesAndNumerics() {
        for dim in [1, 3, 4, 7] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(1700 + dim))) {
                MLXRandom.normal([1, dim]).asType(.float32)
            }
            let gate = withRandomState(MLXRandom.RandomState(seed: UInt64(1710 + dim))) {
                MLXRandom.normal([1, dim]).asType(.float32)
            }
            let w = MLXArray.ones([dim], dtype: .float32)
            let got = NemotronFastNorm.rmsNormGated(x, gate: gate, weight: w, groupSize: dim, eps: 1e-5)
            let ref = Self.upstreamReferenceNorm(x, gate: gate, weight: w, groupSize: dim, eps: 1e-5)
            #expect(Self.errorStats(got, ref).maxAbs <= 1e-5)
        }

        for groupSize in [17, 33, 65, 129] {
            let dims = groupSize * 3
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(1720 + groupSize))) {
                MLXRandom.normal([2, dims]).asType(.float32)
            }
            let gate = withRandomState(MLXRandom.RandomState(seed: UInt64(1750 + groupSize))) {
                MLXRandom.normal([2, dims]).asType(.float32)
            }
            let w = withRandomState(MLXRandom.RandomState(seed: UInt64(1780 + groupSize))) {
                MLXRandom.uniform(low: 0.5, high: 1.5, [dims]).asType(.float32)
            }
            let got = NemotronFastNorm.rmsNormGated(x, gate: gate, weight: w, groupSize: groupSize, eps: 1e-5)
            let ref = Self.upstreamReferenceNorm(x, gate: gate, weight: w, groupSize: groupSize, eps: 1e-5)
            #expect(Self.errorStats(got, ref).maxAbs <= 1e-5)
        }

        let zeros = MLXArray.zeros([2, 64], dtype: .float32)
        let w = MLXArray.ones([64], dtype: .float32)
        let zeroOut = NemotronFastNorm.rmsNormGated(zeros, gate: zeros, weight: w, groupSize: 32, eps: 0)
        #expect(isFinite(zeroOut).all().item(Bool.self))

        let extremeX = MLXArray([Float](repeating: 65504, count: 32) + [Float](repeating: -65504, count: 32)).reshaped(1, 64).asType(.float16)
        let extremeGate = MLXArray([Float](repeating: -1000, count: 32) + [Float](repeating: 10, count: 32)).reshaped(1, 64).asType(.float16)
        let extremeOut = NemotronFastNorm.rmsNormGated(extremeX, gate: extremeGate, weight: w.asType(.float16), groupSize: 32, eps: 1e-5)
        #expect(isFinite(extremeOut).all().item(Bool.self))
    }
}

extension NemotronNormRouterParityTests {
    @Test("MoE router matches FlintRouterKernel and reference sigmoid indices exactly across dtypes", arguments: [DType.float32, .bfloat16, .float16])
    func routerExactIndexParity(dtype: DType) {
        let logits = withRandomState(MLXRandom.RandomState(seed: 1800)) {
            MLXRandom.normal([2, 4, 128]).asType(dtype)
        }
        let bias = withRandomState(MLXRandom.RandomState(seed: 1801)) {
            MLXRandom.uniform(low: -0.25, high: 0.25, [128]).asType(.float32)
        }
        let cfg = NemotronFastRouter.Config(topK: 6, nGroup: 1, topkGroup: 1, normTopkProb: true, routedScalingFactor: 2.5, weightDType: .float32)
        let fast = NemotronFastRouter.route(logits, expertBias: bias, config: cfg, training: false)
        let ref = NemotronFastRouter.route(logits, expertBias: bias, config: cfg, training: true)
        eval(fast.indices, fast.weights, ref.indices, ref.weights)
        #expect(fast.indices.asArray(Int32.self) == ref.indices.asArray(Int32.self))
        #expect(Self.errorStats(fast.weights, ref.weights).maxAbs <= 1e-5)
    }

    @Test("MoE router respects topK==1, unit scale, unnormalized weights, DJ-12 small inputs, ties and non-finite guards")
    func routerSemanticsAndEdgeCases() {
        let logits = withRandomState(MLXRandom.RandomState(seed: 1810)) {
            MLXRandom.normal([3, 16]).asType(.float32)
        }
        let bias = withRandomState(MLXRandom.RandomState(seed: 1811)) {
            MLXRandom.uniform(low: -0.2, high: 0.2, [16]).asType(.float32)
        }
        let top1Cfg = NemotronFastRouter.Config(topK: 1, normTopkProb: true, routedScalingFactor: 1.0)
        let top1Fast = NemotronFastRouter.route(logits, expertBias: bias, config: top1Cfg)
        let top1Ref = NemotronFastRouter.route(logits, expertBias: bias, config: top1Cfg, training: true)
        eval(top1Fast.indices, top1Fast.weights, top1Ref.indices, top1Ref.weights)
        #expect(top1Fast.indices.asArray(Int32.self) == top1Ref.indices.asArray(Int32.self))
        #expect(Self.errorStats(top1Fast.weights, top1Ref.weights).maxAbs <= 1e-6)
        #expect(top1Fast.weights.max().item(Float.self) < 0.999)

        let unnormCfg = NemotronFastRouter.Config(topK: 4, normTopkProb: false, routedScalingFactor: 1.5)
        let unnormFast = NemotronFastRouter.route(logits, expertBias: bias, config: unnormCfg)
        let unnormRef = NemotronFastRouter.route(logits, expertBias: bias, config: unnormCfg, training: true)
        eval(unnormFast.indices, unnormFast.weights, unnormRef.indices, unnormRef.weights)
        #expect(unnormFast.indices.asArray(Int32.self) == unnormRef.indices.asArray(Int32.self))
        #expect(Self.errorStats(unnormFast.weights, unnormRef.weights).maxAbs <= 1e-5)

        let smallLogits = MLXArray([Float(0.5), 0.5, 0.5, 0.5]).reshaped(1, 4)
        let smallBias = MLXArray([Float(0), 0, 0, 0])
        let smallCfg = NemotronFastRouter.Config(topK: 2, normTopkProb: true, routedScalingFactor: 1.0)
        let smallFast = NemotronFastRouter.route(smallLogits, expertBias: smallBias, config: smallCfg)
        eval(smallFast.indices, smallFast.weights)
        #expect(smallFast.indices.asArray(Int32.self) == [0, 1])
        #expect(abs(smallFast.weights.asArray(Float.self)[0] - 0.5) <= 1e-6)

        let badLogits = MLXArray([Float.nan, -Float.infinity, -Float.infinity, -Float.infinity]).reshaped(1, 4)
        let badBias = MLXArray([Float.nan, Float.infinity, -Float.infinity, 0])
        let badOut = NemotronFastRouter.route(badLogits, expertBias: badBias, config: smallCfg)
        eval(badOut.weights)
        #expect(isFinite(badOut.weights).all().item(Bool.self))
    }

    @Test("Grouped MoE routing masks dropped groups with negative infinity even under negative correction bias")
    func groupedRoutingNegativeBiasParity() {
        let logits = MLXArray([Float(4), 4, -4, -4, -1, -1, -1, -1]).reshaped(1, 8)
        let negBias = MLXArray([Float](repeating: -2.0, count: 8))
        let cfg = NemotronFastRouter.Config(topK: 2, nGroup: 2, topkGroup: 1, normTopkProb: true, routedScalingFactor: 2.5)
        let out = NemotronFastRouter.route(logits, expertBias: negBias, config: cfg)
        eval(out.indices, out.weights)
        let indices = out.indices.asArray(Int32.self)
        #expect(Set(indices) == Set([0, 1]))
        #expect(isFinite(out.weights).all().item(Bool.self))
        let weightSum = out.weights.sum().item(Float.self)
        #expect(abs(weightSum - 2.5) <= 1e-5)
    }

    @Test("Fast norm and router match TinyModel.make(.nemotronH) and .sigmoidMoe fixture shapes (#228)")
    func tinyModelFixtureParity() throws {
        let denseModel = try #require(try TinyModel.make(.nemotronH) as? NemotronHModel)
        denseModel.train(false)
        let denseCfg = try JSONDecoder.json5().decode(
            NemotronHConfiguration.self,
            from: Data(TinyModel.Family.nemotronH.config.utf8)
        )
        let mambaDims = denseCfg.mambaNumHeads * denseCfg.mambaHeadDim
        let groupSize = mambaDims / denseCfg.nGroups
        let norm = NemotronFastRMSNormGated(dimensions: mambaDims, eps: denseCfg.layerNormEpsilon, groupSize: groupSize)
        let x = withRandomState(MLXRandom.RandomState(seed: 1820)) {
            MLXRandom.normal([1, 5, mambaDims]).asType(.float32)
        }
        let g = withRandomState(MLXRandom.RandomState(seed: 1821)) {
            MLXRandom.normal([1, 5, mambaDims]).asType(.float32)
        }
        let gotNorm = norm(x, gate: g)
        let refNorm = Self.upstreamReferenceNorm(x, gate: g, weight: norm.weight, groupSize: groupSize, eps: denseCfg.layerNormEpsilon)
        #expect(Self.errorStats(gotNorm, refNorm).maxAbs <= 1e-5)

        let moeModel = try #require(try TinyModel.make(.sigmoidMoe) as? NemotronHModel)
        moeModel.train(false)
        let moeCfg = try JSONDecoder.json5().decode(
            NemotronHConfiguration.self,
            from: Data(TinyModel.Family.sigmoidMoe.config.utf8)
        )
        let routerLogits = withRandomState(MLXRandom.RandomState(seed: 1822)) {
            MLXRandom.normal([1, 4, moeCfg.nRoutedExperts]).asType(.float32)
        }
        let routerBias = withRandomState(MLXRandom.RandomState(seed: 1823)) {
            MLXRandom.uniform(low: -0.3, high: 0.3, [moeCfg.nRoutedExperts]).asType(.float32)
        }
        let groupedCfg = NemotronFastRouter.Config(
            topK: moeCfg.numExpertsPerTok,
            nGroup: moeCfg.nGroup,
            topkGroup: moeCfg.topkGroup,
            normTopkProb: moeCfg.normTopkProb,
            routedScalingFactor: moeCfg.routedScalingFactor
        )
        let grouped = NemotronFastRouter.route(routerLogits, expertBias: routerBias, config: groupedCfg)
        let singleCfg = NemotronFastRouter.Config(
            topK: moeCfg.numExpertsPerTok,
            nGroup: 1,
            topkGroup: 1,
            normTopkProb: moeCfg.normTopkProb,
            routedScalingFactor: moeCfg.routedScalingFactor
        )
        let singleFast = NemotronFastRouter.route(routerLogits, expertBias: routerBias, config: singleCfg)
        let singleRef = NemotronFastRouter.route(routerLogits, expertBias: routerBias, config: singleCfg, training: true)
        eval(grouped.indices, singleFast.indices, singleFast.weights, singleRef.indices, singleRef.weights)
        #expect(grouped.indices.shape == [1, 4, moeCfg.numExpertsPerTok])
        #expect(singleFast.indices.asArray(Int32.self) == singleRef.indices.asArray(Int32.self))
        #expect(Self.errorStats(singleFast.weights, singleRef.weights).maxAbs <= 1e-5)
    }
}
