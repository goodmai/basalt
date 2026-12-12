import BasaltCore
import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltInference

@Suite("Hourglass variable-width causality and Matryoshka dynamic prefix slicing parity (#1295)", .serialized)
struct HourglassMatryoshkaTests {
    @Test(
        "HourglassVariableWidthModel satisfies strict causality: perturbing any suffix token produces exact zero diff at all prefix positions",
        arguments: [(2, 6), (2, 7), (3, 7), (4, 8), (1, 5)]
    )
    func hourglassStrictCausality(pair: (Int, Int)) throws {
        let (factor, length) = pair
        let config = HourglassTransformerConfig(
            vocabularySize: 64,
            outer: HourglassStageDims(hiddenSize: 32, heads: 4, kvHeads: 2, intermediateSize: 64, layerCount: 1),
            inner: HourglassStageDims(hiddenSize: 16, heads: 2, kvHeads: 1, intermediateSize: 32, layerCount: 1),
            outerPostLayers: 1,
            downsampleFactor: factor
        )
        let model = withRandomState(MLXRandom.RandomState(seed: 1295 + UInt64(factor * 17 + length))) {
            let m = HourglassVariableWidthModel(config)
            eval(m)
            return m
        }
        let baseTokens: [Int32] = (0 ..< length).map { Int32(($0 * 7 + 3) % 64) }
        let baseLogits = try model(MLXArray(baseTokens)[.newAxis, 0...]).asType(.float32)
        eval(baseLogits)

        #expect(baseLogits.shape == [1, length, 64])
        #expect(isFinite(baseLogits).all().item(Bool.self))

        for cut in 0 ..< (length - 1) {
            var perturbed = baseTokens
            for idx in (cut + 1) ..< length {
                perturbed[idx] = Int32((Int(perturbed[idx]) + 19) % 64)
            }
            let altLogits = try model(MLXArray(perturbed)[.newAxis, 0...]).asType(.float32)
            let prefixDiff = abs(baseLogits[0, 0 ... cut, 0...] - altLogits[0, 0 ... cut, 0...]).max()
            eval(prefixDiff)
            #expect(prefixDiff.item(Float.self) == 0.0)
        }
    }

    @Test("HourglassVariableWidthModel downsample/upsample matches plain-math reference within 1e-4 (#228)")
    func hourglassDownsampleUpsampleParity() throws {
        let config = HourglassTransformerConfig(
            vocabularySize: 32,
            outer: HourglassStageDims(hiddenSize: 16, heads: 2, kvHeads: 1, intermediateSize: 32, layerCount: 0),
            inner: HourglassStageDims(hiddenSize: 8, heads: 2, kvHeads: 1, intermediateSize: 16, layerCount: 0),
            outerPostLayers: 0,
            downsampleFactor: 2
        )
        let model = withRandomState(MLXRandom.RandomState(seed: 4201)) {
            let m = HourglassVariableWidthModel(config)
            eval(m)
            return m
        }
        let tokens: [Int32] = [1, 5, 9, 13, 17]
        let input = MLXArray(tokens)[.newAxis, 0...]
        let actual = try model(input).asType(.float32)
        let plan = try config.scalePlan(sequenceLength: tokens.count)

        let h = model.embedTokens(input).asType(.float32)
        let normedIn = MLXFast.rmsNorm(h, weight: model.downsampler.norm.weight.asType(.float32), eps: config.normRoPE.rmsNormEps)
        let zerosPrefix = MLXArray.zeros([1, 1, 16], dtype: .float32)
        let shifted = concatenated([zerosPrefix, normedIn], axis: 1)[0..., 0 ..< plan.paddedLength, 0...]
        let grouped = shifted.reshaped(1, plan.shortenedLength, 32)
        let inner = matmul(grouped, model.downsampler.proj.weight.asType(.float32).T)
        let normedInner = MLXFast.rmsNorm(inner, weight: model.upsampler.norm.weight.asType(.float32), eps: config.normRoPE.rmsNormEps)
        let expanded = matmul(normedInner, model.upsampler.proj.weight.asType(.float32).T).reshaped(1, plan.paddedLength, 16)
        let merged = h + expanded[0..., 0 ..< tokens.count, 0...]
        let finalNormed = MLXFast.rmsNorm(merged, weight: model.norm.weight.asType(.float32), eps: config.normRoPE.rmsNormEps)
        let reference = matmul(finalNormed, model.lmHead.weight.asType(.float32).T)

        eval(actual, reference)
        #expect(abs(actual - reference).max().item(Float.self) < 1e-4)
        #expect(argMax(actual, axis: -1).asArray(Int32.self) == argMax(reference, axis: -1).asArray(Int32.self))
    }

    @Test(
        "Matryoshka dynamic width, head, intermediate, and depth slicing matches an explicitly instantiated smaller model exactly (#228)",
        arguments: [
            (false, 32, 2, 1, 64, 2),
            (true, 32, 2, 1, 64, 2),
            (false, 48, 4, 2, 96, 3),
            (true, 16, 2, 2, 32, 1),
        ]
    )
    func matryoshkaSlicingMatchesTruncatedSubModel(
        args: (Bool, Int, Int, Int, Int, Int)
    ) throws {
        let (usesBias, width, heads, kvHeads, intermediate, depth) = args
        let fullDims = try MatryoshkaModelDimensions(
            hiddenSize: 64,
            heads: 4,
            kvHeads: 2,
            headDim: 16,
            intermediateSize: 128,
            layerCount: 4
        ).validated()
        let fullModel = withRandomState(MLXRandom.RandomState(seed: 9001 + UInt64(width + depth))) {
            let m = MatryoshkaTransformerModel(
                dimensions: fullDims,
                vocabularySize: 64,
                rmsNormEps: 1e-5,
                ropeTheta: 10_000.0,
                usesBias: usesBias
            )
            eval(m)
            return m
        }
        let slice = MatryoshkaSliceSpec(
            width: width,
            heads: heads,
            kvHeads: kvHeads,
            intermediateWidth: intermediate,
            depth: depth
        )
        let explicitSub = try fullModel.makeTruncatedSubModel(slice: slice)
        let tokens = MLXArray([Int32(3), 14, 27, 41, 5, 18])[.newAxis, 0...]

        let slicedLogits = try fullModel(tokens, slice: slice).asType(.float32)
        let explicitLogits = try explicitSub(tokens).asType(.float32)
        eval(slicedLogits, explicitLogits)

        let maxDiff = abs(slicedLogits - explicitLogits).max().item(Float.self)
        #expect(maxDiff < 1e-5)
        #expect(argMax(slicedLogits, axis: -1).asArray(Int32.self) == argMax(explicitLogits, axis: -1).asArray(Int32.self))
    }
}
