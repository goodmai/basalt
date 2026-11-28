import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Format A learned 16-level Metal kernels: qmv, 8-row tiled qmm, MoE gather, and TinyModel MACaQ parity (#929, #228)", .serialized)
struct LearnedLevelsMetalTests {
    static let sampleLevels: [Float] = [
        -1.0, -0.78, -0.61, -0.46, -0.34, -0.23, -0.13, -0.04,
        0.04, 0.13, 0.23, 0.34, 0.46, 0.61, 0.78, 1.0,
    ]

    static func deterministicMatrix(rows: Int, cols: Int, scale: Float = 0.35, offset: Float = 0.05) -> MLXArray {
        let count = rows * cols
        let values = (0 ..< count).map { i in
            sin(Float(i * 17 + 3) * 0.013) * scale + offset
        }
        return MLXArray(values, [rows, cols])
    }

    @Test("Dense qmv and 8-row tiled qmm match dequantized reference across all dtypes, group sizes, row counts (1..16), and bias modes (#929)",
          arguments: [DType.float32, .float16, .bfloat16])
    func denseTemplateParity(dtype: DType) {
        let levels = MLXArray(Self.sampleLevels).asType(.bfloat16)
        for groupSize in [32, 64, 128] {
            let w = Self.deterministicMatrix(rows: 64, cols: 256)
            let packed = LearnedLevelsMetal.quantized(w, levels: levels, groupSize: groupSize)
            let noBias = LearnedLevelsWeights(
                codes: packed.codes, scales: packed.scales, biases: nil, levels: packed.levels, groupSize: groupSize)
            let tol: Float = dtype == .float32 ? 2e-3 : (dtype == .float16 ? 2e-2 : 0.15)
            for (weights, label) in [(packed, "withBias"), (noBias, "noBias")] {
                for m in [1, 2, 4, 8, 9, 12, 16] {
                    let x = Self.deterministicMatrix(rows: m, cols: 256, scale: 0.4, offset: -0.02).asType(dtype)
                    let gpu = LearnedLevelsMetal.matmul(x, weights: weights, training: false)
                    let ref = LearnedLevelsMetal.matmul(x, weights: weights, training: true)
                    eval(gpu, ref)
                    #expect(gpu.shape == [m, 64] && gpu.dtype == dtype, "\(dtype) G=\(groupSize) M=\(m) \(label)")
                    let gap = abs(gpu.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                    #expect(gap <= tol, "\(dtype) G=\(groupSize) M=\(m) \(label) gap=\(gap)")
                }
            }
        }
    }

    @Test("MoE gatherMatmul matches dequantized reference across dtypes, group sizes, row counts, bias modes, and per-layer vs per-expert levels (#929)",
          arguments: [DType.float32, .float16, .bfloat16])
    func gatherTemplateParity(dtype: DType) {
        let experts = 4
        let outputs = 48
        let inputs = 128
        let perLayer = MLXArray(Self.sampleLevels).asType(.bfloat16)
        let perExpert = stacked((0 ..< experts).map { e in
            MLXArray(Self.sampleLevels.map { $0 * (0.9 + 0.05 * Float(e)) }).asType(.bfloat16)
        }, axis: 0)
        let tol: Float = dtype == .float32 ? 2e-3 : (dtype == .float16 ? 2e-2 : 6e-2)

        for groupSize in [32, 64, 128] {
            var codeSlices: [MLXArray] = []
            var scaleSlices: [MLXArray] = []
            var biasSlices: [MLXArray] = []
            for e in 0 ..< experts {
                let w = Self.deterministicMatrix(rows: outputs, cols: inputs, scale: 0.3, offset: Float(e) * 0.02)
                let q = LearnedLevelsMetal.quantized(w, levels: perLayer, groupSize: groupSize)
                codeSlices.append(q.codes)
                scaleSlices.append(q.scales)
                biasSlices.append(q.biases!)
            }
            let codes = stacked(codeSlices, axis: 0)
            let scales = stacked(scaleSlices, axis: 0)
            let biases = stacked(biasSlices, axis: 0)
            let variants: [(LearnedLevelsWeights, String)] = [
                (LearnedLevelsWeights(codes: codes, scales: scales, biases: biases, levels: perLayer, groupSize: groupSize), "shared+bias"),
                (LearnedLevelsWeights(codes: codes, scales: scales, biases: nil, levels: perLayer, groupSize: groupSize), "shared+nobias"),
                (LearnedLevelsWeights(codes: codes, scales: scales, biases: biases, levels: perExpert, groupSize: groupSize), "perExpert+bias"),
            ]
            let indices = MLXArray([Int32(2), Int32(0), Int32(3), Int32(-1), Int32(99)])
            for (weights, label) in variants {
                for m in [1, 4, 8, 12] {
                    let x = Self.deterministicMatrix(rows: 5 * m, cols: inputs, scale: 0.3, offset: 0.01)
                        .reshaped(5, m, inputs).asType(dtype)
                    let gpu = LearnedLevelsMetal.gatherMatmul(x, weights: weights, rhsIndices: indices, training: false)
                    let ref = LearnedLevelsMetal.gatherMatmul(x, weights: weights, rhsIndices: indices, training: true)
                    eval(gpu, ref)
                    #expect(gpu.shape == [5, m, outputs] && gpu.dtype == dtype, "\(dtype) G=\(groupSize) M=\(m) \(label)")
                    let gap = abs(gpu.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                    #expect(gap <= tol, "\(dtype) G=\(groupSize) M=\(m) \(label) gap=\(gap)")
                }
            }
        }
    }

    @Test("TinyModel(.qwen3) with MACaQQuantizedLinear learned-levels kernel matches stock dequantized forward on logits and greedy tokens (#228, #929)")
    func tinyDenseModelParity() throws {
        let model = try TinyModel.make(.qwen3)
        let levels = MLXArray(Self.sampleLevels).asType(.bfloat16)
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        var replaced = 0
        for (path, module) in model.namedModules() {
            guard let linear = module as? Linear, path.contains(".mlp."), linear.shape.1 % 32 == 0 else { continue }
            let preScale = MLXArray.ones([linear.shape.1], dtype: .bfloat16)
            let rotatedW = MACaQMath.rotateBlocks(linear.weight.asType(.float32), blockSize: 32)
            let q = LearnedLevelsMetal.quantized(rotatedW, levels: levels, groupSize: 32)
            var spec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
            spec.levels = true
            let layer = MACaQQuantizedLinear(
                packed: MACaQPackedWeights(weight: q.codes, scales: q.scales, biases: q.biases),
                bias: linear.bias, preScale: preScale, spec: spec)
            layer.levels = q.levels
            try MACaQNativeLoader.swapChild(path: path, replacement: layer, named: named, root: model)
            replaced += 1
        }
        #expect(replaced > 0)

        let tokens = MLXArray([Int32(5), 19, 42, 7, 88, 13, 64, 21])[.newAxis]
        for case let (_, layer as MACaQQuantizedLinear) in model.namedModules() { layer.useLearnedLevelsKernel = false }
        let refLogits = model(tokens, cache: nil).asType(.float32)
        for case let (_, layer as MACaQQuantizedLinear) in model.namedModules() { layer.useLearnedLevelsKernel = true }
        let gpuLogits = model(tokens, cache: nil).asType(.float32)
        eval(refLogits, gpuLogits)
        let gap = abs(gpuLogits - refLogits).max().item(Float.self)
        #expect(gap <= 1e-2, "TinyModel(.qwen3) learned-levels max logit gap \(gap)")
        #expect(argMax(gpuLogits, axis: -1).asArray(Int32.self) == argMax(refLogits, axis: -1).asArray(Int32.self))
    }

    @Test("TinyModel(.qwen3Moe) with MACaQSwitchLinear learned-levels gather kernel matches stock dequantized forward on logits and greedy tokens (#228, #929)")
    func tinyMoEModelParity() throws {
        let model = try TinyModel.make(.qwen3Moe)
        let levels = MLXArray(Self.sampleLevels).asType(.bfloat16)
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        var replaced = 0
        for (path, module) in model.namedModules() {
            guard let sw = module as? SwitchLinear else { continue }
            let flat = Dictionary(uniqueKeysWithValues: sw.parameters().flattened())
            guard let w = flat["weight"], w.ndim == 3, w.dim(2) % 32 == 0 else { continue }
            let experts = w.dim(0)
            let outputs = w.dim(1)
            let inputs = w.dim(2)
            var codeSlices: [MLXArray] = []
            var scaleSlices: [MLXArray] = []
            var biasSlices: [MLXArray] = []
            for e in 0 ..< experts {
                let rotatedW = MACaQMath.rotateBlocks(w[e].asType(.float32), blockSize: 32)
                let q = LearnedLevelsMetal.quantized(rotatedW, levels: levels, groupSize: 32)
                codeSlices.append(q.codes)
                scaleSlices.append(q.scales)
                biasSlices.append(q.biases!)
            }
            var spec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
            spec.levels = true
            let geo = MACaQSwitchGeometry(experts: experts, outputs: outputs, inputs: inputs)
            let layer = MACaQSwitchLinear(
                geometry: geo,
                packed: MACaQPackedWeights(
                    weight: stacked(codeSlices, axis: 0),
                    scales: stacked(scaleSlices, axis: 0),
                    biases: stacked(biasSlices, axis: 0)),
                bias: flat["bias"],
                preScale: MLXArray.ones([inputs], dtype: .bfloat16),
                spec: spec)
            layer.levels = levels
            try MACaQNativeLoader.swapChild(path: path, replacement: layer, named: named, root: model)
            replaced += 1
        }
        #expect(replaced > 0)

        let tokens = MLXArray([Int32(5), 19, 42, 7, 88, 13])[.newAxis]
        for case let (_, layer as MACaQSwitchLinear) in model.namedModules() { layer.useLearnedLevelsKernel = false }
        let refLogits = model(tokens, cache: nil).asType(.float32)
        for case let (_, layer as MACaQSwitchLinear) in model.namedModules() { layer.useLearnedLevelsKernel = true }
        let gpuLogits = model(tokens, cache: nil).asType(.float32)
        eval(refLogits, gpuLogits)
        let gap = abs(gpuLogits - refLogits).max().item(Float.self)
        #expect(gap <= 1e-2, "TinyModel(.qwen3Moe) learned-levels max logit gap \(gap)")
        #expect(argMax(gpuLogits, axis: -1).asArray(Int32.self) == argMax(refLogits, axis: -1).asArray(Int32.self))
    }
}
