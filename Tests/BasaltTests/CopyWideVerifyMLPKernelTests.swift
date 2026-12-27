import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum CopyWideTestSupport {
    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func allFinite(_ array: MLXArray) -> Bool {
        let f = array.asType(.float32)
        eval(f)
        return f.asArray(Float.self).allSatisfy(\.isFinite)
    }

    static func tolerance(for dtype: DType, quantized: Bool) -> Float {
        switch dtype {
        case .float32: return quantized ? 2e-4 : 1e-4
        case .float16: return quantized ? 1.5e-2 : 1e-2
        case .bfloat16: return quantized ? 3.5e-2 : 2.5e-2
        default: return 1e-3
        }
    }

    static func makeQwen3Tiny256Model() throws -> any LanguageModel {
        let config256 = TinyModel.Family.qwen3Small.config.replacingOccurrences(
            of: "\"intermediate_size\": 128",
            with: "\"intermediate_size\": 256"
        )
        let model = try TinyModel.Family.qwen3Small.model(Data(config256.utf8))
        if TinyModel.Family.qwen3Small.weightScale != 1 {
            model.update(parameters: model.parameters().mapValues { $0 * TinyModel.Family.qwen3Small.weightScale })
        }
        try model.prepare()
        model.train(false)
        eval(model)
        return model
    }

    static func makeDenseMLP(
        hidden: Int, intermediate: Int, output: Int, bias: Bool, dtype: DType, seed: UInt64
    ) -> (gate: Linear, up: Linear, down: Linear) {
        let scale = Float(0.08)
        let k1 = MLXRandom.key(seed)
        let k2 = MLXRandom.key(seed &+ 1)
        let k3 = MLXRandom.key(seed &+ 2)
        let gateW = (MLXRandom.normal([intermediate, hidden], key: k1) * scale).asType(dtype)
        let upW = (MLXRandom.normal([intermediate, hidden], key: k2) * scale).asType(dtype)
        let downW = (MLXRandom.normal([output, intermediate], key: k3) * scale).asType(dtype)
        let gateB = bias ? (MLXRandom.normal([intermediate], key: k1) * Float(0.03)).asType(dtype) : nil
        let upB = bias ? (MLXRandom.normal([intermediate], key: k2) * Float(0.03)).asType(dtype) : nil
        let downB = bias ? (MLXRandom.normal([output], key: k3) * Float(0.03)).asType(dtype) : nil
        let gate = Linear(weight: gateW, bias: gateB)
        let up = Linear(weight: upW, bias: upB)
        let down = Linear(weight: downW, bias: downB)
        eval(gate, up, down)
        return (gate, up, down)
    }

    static func makeQuantizedMLP(
        dense: (gate: Linear, up: Linear, down: Linear),
        bits: Int,
        groupSize: Int
    ) -> (gate: QuantizedLinear, up: QuantizedLinear, down: QuantizedLinear) {
        let g = QuantizedLinear(dense.gate, groupSize: groupSize, bits: bits, mode: .affine)
        let u = QuantizedLinear(dense.up, groupSize: groupSize, bits: bits, mode: .affine)
        let d = QuantizedLinear(dense.down, groupSize: groupSize, bits: bits, mode: .affine)
        eval(g, u, d)
        return (g, u, d)
    }
}

@Suite("CopyWide 16-slot Verify MLP Kernel (#1402)", .serialized)
struct CopyWideVerifyMLPKernelTests {
    @Test("Geometry validation enforces down width % 256, 8 column parts, (2,16,1)+(2,32,8), and verifyBatch == 16")
    func geometryValidationRejectsIncompatibleWidthsAndGeometries() throws {
        let valid = try CopyWideGeometryConfig(hiddenSize: 64, intermediateSize: 256, outputSize: 64)
        #expect(valid.verifyBatch == 16)
        #expect(valid.gateUpGeometry.tuple == (2, 16, 1))
        #expect(valid.downGeometry.tuple == (2, 32, 8))
        #expect(valid.gateUpGeometry.threadsPerThreadgroup == 512)
        #expect(valid.downGeometry.threadsPerThreadgroup == 1024)
        #expect(valid.isVerifySequenceLength(16))
        #expect(!valid.isVerifySequenceLength(1))
        #expect(valid.isDecodePassthrough(1))

        let qwenSmall = try TinyModel.make(.qwen3Small)
        qwenSmall.train(false)
        let smallTriple = try EditOpExecutor.resolveMLPProjectionTriple(at: "model.layers.0.mlp", in: qwenSmall)
        #expect(throws: CopyWideGeometryError.incompatibleDownInputWidth(width: 128, requiredDivisor: 256)) {
            _ = try CopyWideGeometryConfig(gateProj: smallTriple.gate, upProj: smallTriple.up, downProj: smallTriple.down)
        }

        for badWidth in [0, 32, 64, 128, 192, 255, 257, 384] {
            #expect(throws: CopyWideGeometryError.incompatibleDownInputWidth(width: badWidth, requiredDivisor: 256)) {
                try CopyWideGeometryConfig.validate(downInputWidth: badWidth)
            }
        }

        for badParts in [1, 2, 4, 16] {
            #expect(throws: CopyWideGeometryError.incompatibleColumnParts(expected: 8, actual: badParts)) {
                try CopyWideGeometryConfig.validate(downInputWidth: 256, downColumnParts: badParts)
            }
        }

        let badGateUp = CopyWideLaunchGeometry(rowBlocks: 2, simdGroups: 32, columnParts: 1)
        #expect(throws: CopyWideGeometryError.unsupportedGeometry(stage: "gate_up", geometry: badGateUp)) {
            _ = try CopyWideGeometryConfig(hiddenSize: 64, intermediateSize: 256, outputSize: 64, gateUpGeometry: badGateUp)
        }

        let badDown = CopyWideLaunchGeometry(rowBlocks: 2, simdGroups: 16, columnParts: 8)
        #expect(throws: CopyWideGeometryError.unsupportedGeometry(stage: "down", geometry: badDown)) {
            _ = try CopyWideGeometryConfig(hiddenSize: 64, intermediateSize: 256, outputSize: 64, downGeometry: badDown)
        }

        #expect(throws: CopyWideGeometryError.invalidVerifyBatch(expected: 16, actual: 8)) {
            try CopyWideGeometryConfig.validate(downInputWidth: 256, verifyBatch: 8)
        }

        let mlpMismatch = CopyWideTestSupport.makeDenseMLP(hidden: 64, intermediate: 256, output: 64, bias: false, dtype: .float32, seed: 140201)
        let wrongDown = Linear(weight: MLXArray.zeros([64, 512], dtype: .float32), bias: nil)
        #expect(throws: CopyWideGeometryError.self) {
            _ = try CopyWideGeometryConfig(gateProj: mlpMismatch.gate, upProj: mlpMismatch.up, downProj: wrongDown)
        }
    }

    @Test("Dense 16-slot CopyWide MLP verify kernel matches stock MLX Linear SwiGLU & GeGLU on TinyModel qwen3Small (256-wide) and CPU fallback")
    func denseVerifyParityOnTinyModelQwen3Small() throws {
        NativeKernelStatus.reset()
        let model = try CopyWideTestSupport.makeQwen3Tiny256Model()
        let triple = try EditOpExecutor.resolveMLPProjectionTriple(at: "model.layers.0.mlp", in: model)
        let tokens = MLXArray((0 ..< 16).map { Int32(($0 * 11 + 3) % 256) }).reshaped(1, 16)
        let modelLogits = model(tokens, cache: try model.newCache(parameters: nil))
        eval(modelLogits)
        #expect(modelLogits.shape == [1, 16, 256])

        for activation in GatedActivation.allCases {
            let config = try CopyWideGeometryConfig(
                gateProj: triple.gate, upProj: triple.up, downProj: triple.down, activation: activation
            )
            let verifyWrapper = try CopyWideVerifyMLP(
                gateProj: triple.gate, upProj: triple.up, downProj: triple.down, activation: activation
            )
            for dtype in [DType.float32, .float16, .bfloat16] {
                let x = (MLXRandom.normal([16, 64], key: MLXRandom.key(140210)) * Float(0.25)).asType(dtype)
                let gpuOut = verifyWrapper(x)
                let refOut = CopyWideVerifyMLPKernel.referenceForward(
                    x, gateProj: triple.gate, upProj: triple.up, downProj: triple.down, activation: activation
                )
                let cpuOut = Device.withDefaultDevice(.cpu) {
                    CopyWideVerifyMLPKernel.forward(x, gateProj: triple.gate, upProj: triple.up, downProj: triple.down, config: config)
                }
                let gateOut = triple.gate(x)
                let upOut = triple.up(x)
                let act = activation == .silu ? MLXNN.silu(gateOut) * upOut : MLXNN.geluApproximate(gateOut) * upOut
                let splitKDown = try CopyWideVerifyMLPKernel.downSplitK(act, downProj: triple.down)
                eval(gpuOut, refOut, cpuOut, splitKDown)

                let tol = CopyWideTestSupport.tolerance(for: dtype, quantized: false)
                #expect(CopyWideTestSupport.allFinite(gpuOut))
                #expect(CopyWideTestSupport.maxAbsDiff(gpuOut, refOut) <= tol)
                #expect(CopyWideTestSupport.maxAbsDiff(gpuOut, cpuOut) <= tol)
                #expect(CopyWideTestSupport.maxAbsDiff(gpuOut, splitKDown) <= tol)
            }
        }
        if Device.defaultDevice() == .gpu {
            #expect((NativeKernelStatus.snapshot().entry(for: .verifyGemm)?.metalActiveHits ?? 0) > 0)
        }
    }

    @Test("Quantized 16-slot CopyWide MLP verify kernel matches stock QuantizedLinear 4-bit/8-bit SwiGLU & GeGLU and Split-K reduction")
    func quantizedVerifyParitySwiGLUAndGeGLU() throws {
        let dense = CopyWideTestSupport.makeDenseMLP(hidden: 64, intermediate: 512, output: 64, bias: true, dtype: .bfloat16, seed: 140220)
        let xBatched = (MLXRandom.normal([2, 16, 64], key: MLXRandom.key(140225)) * Float(0.2)).asType(.bfloat16)

        for (bits, groupSize) in [(4, 32), (4, 64), (8, 32), (8, 64)] {
            let q = CopyWideTestSupport.makeQuantizedMLP(dense: dense, bits: bits, groupSize: groupSize)
            for activation in GatedActivation.allCases {
                let got = try CopyWideVerifyMLPKernel.forward(
                    xBatched, gateProj: q.gate, upProj: q.up, downProj: q.down, activation: activation
                )
                let ref = CopyWideVerifyMLPKernel.referenceForward(
                    xBatched, gateProj: q.gate, upProj: q.up, downProj: q.down, activation: activation
                )
                let cpu = Device.withDefaultDevice(.cpu) {
                    try? CopyWideVerifyMLPKernel.forward(
                        xBatched, gateProj: q.gate, upProj: q.up, downProj: q.down, activation: activation
                    )
                }
                let unwrappedCPU = try #require(cpu)
                let act = activation == .silu ? MLXNN.silu(q.gate(xBatched)) * q.up(xBatched) : MLXNN.geluApproximate(q.gate(xBatched)) * q.up(xBatched)
                let downOnly = try CopyWideVerifyMLPKernel.downSplitK(act, downProj: q.down)
                eval(got, ref, unwrappedCPU, downOnly)

                let tol = CopyWideTestSupport.tolerance(for: .bfloat16, quantized: true)
                #expect(got.shape == [2, 16, 64])
                #expect(CopyWideTestSupport.allFinite(got))
                #expect(CopyWideTestSupport.maxAbsDiff(got, ref) <= tol)
                #expect(CopyWideTestSupport.maxAbsDiff(got, unwrappedCPU) <= tol)
                #expect(CopyWideTestSupport.maxAbsDiff(got, downOnly) <= tol)
            }
        }
    }

    @Test("T=1 decode passthrough preserves exact stock output on TinyModel qwen3Small (128-wide) and 256-wide quantized MLP")
    func decodeT1PassthroughAndNonVerifyLengths() throws {
        let qwenSmall = try TinyModel.make(.qwen3Small)
        qwenSmall.train(false)
        let smallTriple = try EditOpExecutor.resolveMLPProjectionTriple(at: "model.layers.0.mlp", in: qwenSmall)
        #expect(!CopyWideVerifyMLPKernel.shouldUseVerifyKernel(sequenceLength: 1))
        #expect(CopyWideVerifyMLPKernel.shouldUseVerifyKernel(sequenceLength: 16))
        #expect(!CopyWideVerifyMLPKernel.shouldUseVerifyKernel(sequenceLength: 5))

        for xShape in [[1, 64], [2, 1, 64]] {
            let x1 = MLXRandom.normal(xShape, key: MLXRandom.key(140230)).asType(.float32)
            let got = try CopyWideVerifyMLPKernel.forward(
                x1, gateProj: smallTriple.gate, upProj: smallTriple.up, downProj: smallTriple.down, activation: .silu
            )
            let ref = CopyWideVerifyMLPKernel.referenceForward(
                x1, gateProj: smallTriple.gate, upProj: smallTriple.up, downProj: smallTriple.down, activation: .silu
            )
            eval(got, ref)
            #expect(got.shape == ref.shape)
            #expect(CopyWideTestSupport.maxAbsDiff(got, ref) == 0.0)
        }

        let dense256 = CopyWideTestSupport.makeDenseMLP(hidden: 64, intermediate: 256, output: 64, bias: false, dtype: .float16, seed: 140235)
        let q256 = CopyWideTestSupport.makeQuantizedMLP(dense: dense256, bits: 4, groupSize: 64)
        let wrapper = try CopyWideVerifyMLP(gateProj: q256.gate, upProj: q256.up, downProj: q256.down, activation: .geluApprox)
        let xDecode = MLXRandom.normal([1, 64], key: MLXRandom.key(140236)).asType(.float16)
        let xPrefill = MLXRandom.normal([5, 64], key: MLXRandom.key(140237)).asType(.float16)
        let gotDecode = wrapper(xDecode)
        let refDecode = CopyWideVerifyMLPKernel.referenceForward(xDecode, gateProj: q256.gate, upProj: q256.up, downProj: q256.down, activation: .geluApprox)
        let gotPrefill = wrapper(xPrefill)
        let refPrefill = CopyWideVerifyMLPKernel.referenceForward(xPrefill, gateProj: q256.gate, upProj: q256.up, downProj: q256.down, activation: .geluApprox)
        eval(gotDecode, refDecode, gotPrefill, refPrefill)
        #expect(CopyWideTestSupport.maxAbsDiff(gotDecode, refDecode) == 0.0)
        #expect(CopyWideTestSupport.maxAbsDiff(gotPrefill, refPrefill) == 0.0)
    }

    @Test("DJ-12 small-buffer (< 8 elems), R1 odd/non-tile shapes, R8 numerical extremes, and DJ-22 64-bit offsets parity")
    func adversarialBoundsAndSmallBuffersSafety() throws {
        for (hidden, output) in [(1, 3), (4, 7), (17, 33), (33, 65), (65, 129)] {
            let mlp = CopyWideTestSupport.makeDenseMLP(
                hidden: hidden, intermediate: 256, output: output, bias: true, dtype: .float32, seed: UInt64(140240 + hidden)
            )
            let x = (MLXRandom.normal([16, hidden], key: MLXRandom.key(UInt64(140260 + output))) * Float(0.3)).asType(.float32)
            let got = try CopyWideVerifyMLPKernel.forward(x, gateProj: mlp.gate, upProj: mlp.up, downProj: mlp.down, activation: .silu)
            let ref = CopyWideVerifyMLPKernel.referenceForward(x, gateProj: mlp.gate, upProj: mlp.up, downProj: mlp.down, activation: .silu)
            eval(got, ref)
            #expect(got.shape == [16, output])
            #expect(CopyWideTestSupport.allFinite(got))
            #expect(CopyWideTestSupport.maxAbsDiff(got, ref) <= 1e-4)
        }

        let extremeMLP = CopyWideTestSupport.makeDenseMLP(hidden: 32, intermediate: 256, output: 32, bias: false, dtype: .float16, seed: 140280)
        let extremeVals = MLXArray([Float](repeating: -120.0, count: 8 * 32) + [Float](repeating: 120.0, count: 8 * 32), [16, 32]).asType(.float16)
        for act in GatedActivation.allCases {
            let out = try CopyWideVerifyMLPKernel.forward(
                extremeVals, gateProj: extremeMLP.gate, upProj: extremeMLP.up, downProj: extremeMLP.down, activation: act
            )
            eval(out)
            #expect(CopyWideTestSupport.allFinite(out))
        }

        let largeBatchMLP = CopyWideTestSupport.makeDenseMLP(hidden: 64, intermediate: 512, output: 128, bias: false, dtype: .bfloat16, seed: 140290)
        let xLarge = (MLXRandom.normal([4, 16, 64], key: MLXRandom.key(140295)) * Float(0.15)).asType(.bfloat16)
        let gotLarge = try CopyWideVerifyMLPKernel.forward(xLarge, gateProj: largeBatchMLP.gate, upProj: largeBatchMLP.up, downProj: largeBatchMLP.down)
        let refLarge = CopyWideVerifyMLPKernel.referenceForward(xLarge, gateProj: largeBatchMLP.gate, upProj: largeBatchMLP.up, downProj: largeBatchMLP.down)
        eval(gotLarge, refLarge)
        #expect(gotLarge.shape == [4, 16, 128])
        #expect(CopyWideTestSupport.maxAbsDiff(gotLarge, refLarge) <= 3e-2)
    }
}

extension CopyWideVerifyMLPKernelTests {
    @Test("Narrow CopyWide down dispatch keeps all eight reduction partitions across incomplete row tiles")
    func narrowDownDispatch() throws {
        let compact = CopyWideGeometryConfig.downLaunchGeometry(apple9OrNewer: false)
        let wide = CopyWideGeometryConfig.downLaunchGeometry(apple9OrNewer: true)
        #expect(wide == CopyWideGeometryConfig.defaultDownGeometry)
        #expect(compact.threadsPerThreadgroup == 512)
        #expect(compact.rowsPerThreadgroup * 2 == wide.rowsPerThreadgroup)
        #expect(compact.columnParts == wide.columnParts)
        let model = try TinyModel.make(.qwen3Small)
        let projection = try EditOpExecutor.resolveMLPProjectionTriple(at: "model.layers.0.mlp", in: model)
        let x = MLXRandom.normal([2, 16, 64], key: MLXRandom.key(140236))
        let activation = concatenated([projection.up(x), projection.gate(x)], axis: -1).asType(.float32)
        let weights = projection.down.weight[0 ..< 35]
        let dense = Linear(weight: concatenated([weights, weights], axis: -1).asType(.float32))
        try #require(activation.shape == [2, 16, 256])
        let layers = [dense] + [4, 8].map { QuantizedLinear(dense, groupSize: 64, bits: $0, mode: .affine) as Linear }
        for layer in layers {
            let actual = try CopyWideVerifyMLPKernel.downSplitK(
                activation, downProj: layer, geometry: wide, useMetal: true, allowWideGroup: false)
            let standard = try CopyWideVerifyMLPKernel.downSplitK(activation, downProj: layer)
            let reference = layer(activation)
            eval(actual, standard, reference)
            try #require(actual.shape == [2, 16, 35])
            #expect(CopyWideTestSupport.maxAbsDiff(actual, standard) == 0)
            let tolerance = CopyWideTestSupport.tolerance(for: .float32, quantized: layer is QuantizedLinear)
            #expect(CopyWideTestSupport.maxAbsDiff(actual, reference) <= tolerance)
            #expect(actual.argMax(axis: -1).asArray(Int32.self) == reference.argMax(axis: -1).asArray(Int32.self))
        }
    }
}
