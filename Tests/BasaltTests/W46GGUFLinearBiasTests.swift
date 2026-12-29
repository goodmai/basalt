import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W46GGUFLinearBiasTests", .serialized)
struct W46GGUFLinearBiasTests {
    static let biasedFormats: [GGMLType] = [.q8_0, .q4K, .q6K, .q4_0, .iq4XS, .q2_0]
    static let fastFormats: [GGMLType] = [.q8_0, .q4K, .q6K, .q4_0, .iq4XS]

    private static func makeFixture(
        type: GGMLType,
        outputs: Int = 33,
        inputs: Int = 256,
        seed: UInt64
    ) -> (packed: MLXArray, dense: MLXArray, bias: MLXArray) {
        let blocksPerRow = inputs / type.block.elements
        let bytes = GGUFKernelTests.blocks(type, count: outputs * blocksPerRow, seed: seed, scale: 0.004)
        let packed = GGUFKernelTests.packed(bytes, rows: outputs)
        let dense = GGUFKernelTests.dense(bytes, type, rows: outputs, columns: inputs)
        let bias = MLXRandom.normal([outputs], key: MLXRandom.key(seed &+ 907)) * Float(0.5)
        eval(packed, dense, bias)
        return (packed, dense, bias)
    }

    private static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    @Test("GGUFLinear adds bias exactly and matches dense Linear within 1e-5 relative max error for decode, strided prefill and batches (#228)", arguments: biasedFormats)
    func biasedGGUFLinearParityAcrossDecodePrefillAndBatched(type: GGMLType) throws {
        let (outputs, inputs) = (33, 256)
        let fixture = Self.makeFixture(type: type, outputs: outputs, inputs: inputs, seed: UInt64(type.rawValue) &* 29 &+ 13)
        let biasedLayer = GGUFLinear(type: type, outputs: outputs, inputs: inputs, bias: fixture.bias)
        try biasedLayer.update(parameters: ModuleParameters.unflattened(["weight": fixture.packed]), verify: [.noUnusedKeys, .shapeMismatch])
        let unbiasedLayer = GGUFLinear(type: type, outputs: outputs, inputs: inputs)
        try unbiasedLayer.update(parameters: ModuleParameters.unflattened(["weight": fixture.packed]), verify: .all)
        let reference = Linear(weight: fixture.dense, bias: fixture.bias)
        eval(biasedLayer, unbiasedLayer, reference)

        for (idx, shape) in [[1, 1, inputs], [1, 17, inputs], [2, 1, inputs], [2, 17, inputs], [1, 17, inputs + 16]].enumerated() {
            let storage = MLXRandom.normal(shape, key: MLXRandom.key(UInt64(type.rawValue) &* 101 &+ UInt64(idx)))
            let x = shape[2] == inputs ? storage : storage[0..., 0..., ..<inputs]
            let actual = biasedLayer(x)
            let expected = reference(x)
            let withoutBias = unbiasedLayer(x)
            eval(actual, expected, withoutBias)
            #expect(actual.shape == expected.shape && actual.dtype == .float32)
            #expect(Self.maxAbsDiff(actual, withoutBias + fixture.bias) == 0, "\(type.name) storage \(shape) bias mismatch")
            let err = GGUFKernelTests.relativeError(actual, expected)
            #expect(err < 1e-5, "\(type.name) storage \(shape) relative max error \(err)")
            #expect(Self.maxAbsDiff(actual, withoutBias) > 0.1, "\(type.name) shape \(shape) bias must shift output")
        }
    }

    @Test("Biased GGUFLinear preserves bias across update(parameters:), preserves activation dtype, and applies bias on fallback paths (#228)")
    func biasUpdateDTypeAndFallbackPaths() throws {
        let (outputs, inputs) = (33, 256)
        let fixture = Self.makeFixture(type: .q8_0, outputs: outputs, inputs: inputs, seed: 4601)
        let snapshot = fixture.bias + Float(0)
        eval(snapshot)
        let layer = GGUFLinear(type: .q8_0, outputs: outputs, inputs: inputs, bias: fixture.bias)
        let updatedBias = MLXRandom.normal([outputs], key: MLXRandom.key(4602)) * Float(0.75)
        try layer.update(parameters: ModuleParameters.unflattened(["weight": fixture.packed, "bias": updatedBias]), verify: .all)
        eval(layer, updatedBias)
        #expect(Self.maxAbsDiff(fixture.bias, snapshot) == 0)

        let ref = Linear(weight: fixture.dense, bias: updatedBias)
        let x17 = MLXRandom.normal([1, 17, inputs], key: MLXRandom.key(4603))
        #expect(Self.maxAbsDiff(layer(x17), ref(x17)) < 1e-4)

        let cpuOut = Device.withDefaultDevice(.cpu) { layer(x17) }
        #expect(Self.maxAbsDiff(cpuOut, ref(x17)) < 1e-4)

        let nonApple9Out = GGUFGlimmerFastKernels.$forceApple9Override.withValue(false) { layer(x17) }
        #expect(Self.maxAbsDiff(nonApple9Out, ref(x17)) < 1e-4)

        layer.train(true)
        let trainOut = layer(x17)
        layer.train(false)
        #expect(Self.maxAbsDiff(trainOut, ref(x17)) < 1e-4)

        for dtype in [DType.bfloat16, .float16] {
            for rows in [1, 17] {
                let xLow = MLXRandom.normal([1, rows, inputs], key: MLXRandom.key(4610 &+ UInt64(rows))).asType(dtype)
                let outLow = layer(xLow)
                let refLow = Linear(weight: fixture.dense.asType(dtype), bias: updatedBias.asType(dtype))(xLow)
                eval(outLow, refLow)
                #expect(outLow.dtype == dtype)
                let unshifted = GGUFKernels.linear(xLow, fixture.packed, type: .q8_0, columns: inputs, training: false)
                #expect(Self.maxAbsDiff(outLow, unshifted + updatedBias.asType(dtype)) == 0)
                let err = GGUFKernelTests.relativeError(outLow, refLow.asType(.float32))
                #expect(err < (dtype == .bfloat16 ? 1e-2 : 2e-3), "\(dtype) rows \(rows) relative max error \(err)")
            }
        }

        let f64Bias = updatedBias.asType(.float64, stream: .cpu)
        eval(f64Bias)
        let f64Layer = GGUFLinear(type: .q8_0, outputs: outputs, inputs: inputs, bias: f64Bias)
        try f64Layer.update(parameters: ModuleParameters.unflattened(["weight": fixture.packed]), verify: [.noUnusedKeys, .shapeMismatch])
        let x1 = MLXRandom.normal([1, 1, inputs], key: MLXRandom.key(4620))
        let f64Out = f64Layer(x1)
        eval(f64Out)
        #expect(Self.maxAbsDiff(f64Out, ref(x1)) < 1e-4)

        let zeroInLayer = GGUFLinear(type: .q8_0, outputs: 8, inputs: 0, bias: updatedBias[0 ..< 8])
        let zeroInOut = zeroInLayer(MLXArray.zeros([2, 0], dtype: .float32))
        let emptyBatchOut = layer(MLXArray.zeros([0, inputs], dtype: .float32))
        eval(zeroInOut, emptyBatchOut)
        #expect(zeroInOut.shape == [2, 8] && Self.maxAbsDiff(zeroInOut[0], updatedBias[0 ..< 8]) == 0)
        #expect(emptyBatchOut.shape == [0, outputs])
    }

    @Test("Non-biased GGUFLinear remains bit-exact unchanged across decode T=1, prefill T=17, and batched B=2", arguments: fastFormats)
    func nonBiasedGGUFLinearIsBitExact(type: GGMLType) throws {
        let (outputs, inputs) = (33, 256)
        let fixture = Self.makeFixture(type: type, outputs: outputs, inputs: inputs, seed: UInt64(type.rawValue) &* 37 &+ 5)
        let layer = GGUFLinear(type: type, outputs: outputs, inputs: inputs)
        #expect(layer.bias == nil)
        try layer.update(parameters: ModuleParameters.unflattened(["weight": fixture.packed]), verify: .all)
        eval(layer)

        for (idx, shape) in [[1, 1, inputs], [1, 17, inputs], [2, 17, inputs]].enumerated() {
            let x = MLXRandom.normal(shape, key: MLXRandom.key(UInt64(type.rawValue) &* 53 &+ UInt64(idx)))
            let actual = layer(x)
            let direct = GGUFKernels.linear(x, fixture.packed, type: type, columns: inputs, training: false)
            let equal = (actual .== direct).all()
            eval(equal)
            #expect(equal.item(Bool.self), "\(type.name) shape \(shape) non-biased output drifted")
        }
    }

    private static func buildBiasedQwen2Plan(
        in model: Qwen2Model
    ) -> (entries: [String: GGUFNativeLoader.Entry], packed: [(String, MLXArray)], dense: [(String, MLXArray)], zeroBias: [(String, MLXArray)], biasedCount: Int) {
        var entries: [String: GGUFNativeLoader.Entry] = [:]
        var packed: [(String, MLXArray)] = []
        var dense: [(String, MLXArray)] = []
        var zeroBias: [(String, MLXArray)] = []
        var biasedCount = 0
        for (index, (path, module)) in model.leafModules().flattened().enumerated() {
            guard let linear = module as? Linear else { continue }
            let (rows, columns) = linear.shape
            guard columns.isMultiple(of: GGMLType.q8_0.block.elements) else { continue }
            let bytes = GGUFKernelTests.blocks(.q8_0, count: rows * columns / 32, seed: UInt64(index) &+ 800, scale: 0.002)
            entries[path] = GGUFNativeLoader.Entry(type: GGMLType.q8_0.name, dtype: "\(linear.weight.dtype)")
            packed.append((path + ".weight", GGUFKernelTests.packed(bytes, rows: rows)))
            dense.append((path + ".weight", GGUFKernelTests.dense(bytes, .q8_0, rows: rows, columns: columns).asType(linear.weight.dtype)))
            if let originalBias = linear.bias {
                biasedCount += 1
                let bias = (MLXRandom.normal([rows], key: MLXRandom.key(UInt64(index) &+ 900)) * Float(0.25)).asType(originalBias.dtype)
                dense.append((path + ".bias", bias))
                zeroBias.append((path + ".bias", MLXArray.zeros([rows], dtype: originalBias.dtype)))
            }
        }
        return (entries, packed, dense, zeroBias, biasedCount)
    }

    @Test("GGUFNativeLoader installs biased Qwen2.5-style Qwen2Model linears without throwing and matches dense logits (#1779, #228)")
    func nativeLoaderInstallsBiasedQwen2ModelWithParity() throws {
        let config = try JSONDecoder().decode(Qwen2Configuration.self, from: Data(TinyModel.config.utf8))
        let model = withRandomState(MLXRandom.RandomState(seed: 4646)) { Qwen2Model(config) }
        let plan = Self.buildBiasedQwen2Plan(in: model)
        #expect(plan.biasedCount >= 6)

        model.update(parameters: ModuleParameters.unflattened(plan.dense))
        eval(model)
        let prefillTokens = MLXArray((0 ..< 17).map { Int32(($0 * 13 + 5) % 256) })[.newAxis]
        let decodeTokens = MLXArray([Int32(42)])[.newAxis]
        let batchedTokens = MLXArray([Int32(1), 9, 17, 25, 33, 41, 49, 57, 65, 73], [2, 5])
        let refPrefill = model(prefillTokens, cache: nil)
        let refDecode = model(decodeTokens, cache: nil)
        let refBatched = model(batchedTokens, cache: nil)
        eval(refPrefill, refDecode, refBatched)

        try GGUFNativeLoader.install(plan.entries, in: model)
        let leaves = Dictionary(uniqueKeysWithValues: model.leafModules().flattened())
        let kProj = try #require(leaves["model.layers.0.self_attn.k_proj"] as? GGUFLinear)
        let oProj = try #require(leaves["model.layers.0.self_attn.o_proj"] as? GGUFLinear)
        #expect(kProj.bias != nil && oProj.bias == nil)

        try model.update(parameters: ModuleParameters.unflattened(plan.packed), verify: [.noUnusedKeys, .shapeMismatch])
        eval(model)
        let gotPrefill = model(prefillTokens, cache: nil)
        let gotDecode = model(decodeTokens, cache: nil)
        let gotBatched = model(batchedTokens, cache: nil)
        eval(gotPrefill, gotDecode, gotBatched)

        #expect(Self.maxAbsDiff(gotPrefill, refPrefill) < 1e-4)
        #expect(Self.maxAbsDiff(gotDecode, refDecode) < 1e-4)
        #expect(Self.maxAbsDiff(gotBatched, refBatched) < 1e-4)
        #expect(argMax(gotPrefill, axis: -1).asArray(Int32.self) == argMax(refPrefill, axis: -1).asArray(Int32.self))
        #expect(argMax(gotDecode, axis: -1).asArray(Int32.self) == argMax(refDecode, axis: -1).asArray(Int32.self))

        try model.update(parameters: ModuleParameters.unflattened(plan.zeroBias), verify: [.noUnusedKeys, .shapeMismatch])
        let zeroedPrefill = model(prefillTokens, cache: nil)
        #expect(Self.maxAbsDiff(zeroedPrefill, refPrefill) > 1e-2)
    }
}
