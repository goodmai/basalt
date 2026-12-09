import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct MACaQExpertLayout: Sendable {
    let hadamardBlock: Int
    let preScale: ExpertTensor?
    let levels: ExpertTensor?
    let codebook: ExpertTensor?
    let scalesDTypeIsBFloat16: Bool
}

struct MACaQSharedArrays {
    let preScale: MLXArray?
    let levels: MLXArray?
    let codebook: MLXArray?
}

extension ExpertLayout {
    var slotTensors: [ExpertTensor?] {
        [weight, scales, biases, bias, macaq?.preScale, macaq?.levels, macaq?.codebook]
    }
}

private struct StreamQuantConfig {
    let groupSize: Int
    let bits: Int
    let mode: QuantizationMode
    let sorted: Bool
}

final class MACaQStreamedSwitchLinear: SwitchLinear, UntracedModule {
    let store: ExpertStore
    let module: Int
    let sharedPreScale: MLXArray?
    let sharedLevels: MLXArray?
    let sharedCodebook: MLXArray?
    var activationDType: DType?
    var useQ3Kernel = false
    var useLearnedLevelsKernel = true
    var useVectorCodebookKernel = true

    init(store: ExpertStore, module: Int, shared: MACaQSharedArrays? = nil) {
        self.store = store
        self.module = module
        self.sharedPreScale = shared?.preScale
        self.sharedLevels = shared?.levels
        self.sharedCodebook = shared?.codebook
        let layout = store.layouts[module]
        let dimensions = layout.dimensions
        super.init(
            inputDims: dimensions.input, outputDims: dimensions.output, numExperts: layout.numExperts,
            weight: MLXArray.zeros([1], dtype: layout.weight.dtype))
        freeze()
    }

    override func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
        let layout = store.layouts[module]
        guard let macaq = layout.macaq else { return x }
        if indices.size == 0 {
            return MLXArray.zeros(
                StreamedSwitchLinear.emptyOutputShape(x: x, indices: indices, outputDims: layout.dimensions.output),
                dtype: x.dtype)
        }
        let routed = store.step(module: module, x: x, indices: indices, sortedIndices: sortedIndices)
        let ids = Array(Set(routed)).sorted()
        let sorted = StreamedSwitchLinear.residentKernel(
            sorted: sortedIndices, assignments: indices.size, experts: layout.numExperts, quantized: true)
        let output: MLXArray
        if let slots = store.slots(module: module, ids), let arrays = store.slotArrays(module: module) {
            if sorted, !zip(slots, slots.dropFirst()).allSatisfy(<) {
                let mapped = store.mapRouted(module: module, routed, ids: ids, slots: nil)
                output = project(x, arrays.taking(slots), MLXArray(mapped, indices.shape), macaq: macaq, sorted: true)
            } else {
                let mapped = store.mapRouted(module: module, routed, ids: ids, slots: slots)
                output = project(x, arrays, MLXArray(mapped, indices.shape), macaq: macaq, sorted: sorted)
            }
        } else {
            let mapped = store.mapRouted(module: module, routed, ids: ids, slots: nil)
            output = project(x, store.read(module: module, ids), MLXArray(mapped, indices.shape), macaq: macaq, sorted: sorted)
        }
        if store.isSingleTokenExit(module: module) { asyncEval(output) }
        return output
    }

    private func project(
        _ x: MLXArray,
        _ experts: ExpertArrays,
        _ indices: MLXArray,
        macaq: MACaQExpertLayout,
        sorted: Bool
    ) -> MLXArray {
        let layout = store.layouts[module]
        guard let quant = layout.quantization, let scales = experts.scales else {
            return MLXArray.zeros(
                StreamedSwitchLinear.emptyOutputShape(x: x, indices: indices, outputDims: layout.dimensions.output),
                dtype: x.dtype)
        }
        let input = x.dtype == .float32 ? activationDType.map { x.asType($0) } ?? x : x
        let preScale = experts.preScale ?? sharedPreScale ?? MLXArray.ones([layout.dimensions.input], dtype: input.dtype)
        let rotated = MACaQFusedKernels.switchBlockHadamard(
            input, indices: indices, preScale: preScale, blockSize: macaq.hadamardBlock, numExperts: experts.weight.dim(0))
        let config = StreamQuantConfig(groupSize: quant.groupSize, bits: quant.bits, mode: quant.mode, sorted: sorted)
        var result = dispatchMatmul(rotated, indices: indices, experts: experts, scales: scales, config: config)
        if let bias = experts.bias {
            result = result + MLX.expandedDimensions(bias[indices], axis: -2)
        }
        return result.dtype == x.dtype ? result : result.asType(x.dtype)
    }

    private func dispatchMatmul(
        _ rotated: MLXArray,
        indices: MLXArray,
        experts: ExpertArrays,
        scales: MLXArray,
        config: StreamQuantConfig
    ) -> MLXArray {
        if let levels = experts.levels ?? sharedLevels {
            let lvWeights = LearnedLevelsWeights(
                codes: experts.weight, scales: scales, biases: experts.biases, levels: levels, groupSize: config.groupSize)
            return LearnedLevelsMetal.gatherMatmul(rotated, weights: lvWeights, rhsIndices: indices, training: !useLearnedLevelsKernel)
        }
        if let codebook = experts.codebook ?? sharedCodebook {
            let vqWeights = VectorCodebookWeights(
                codes: experts.weight, scales: scales, codebook: codebook, groupSize: config.groupSize)
            return VectorCodebookMetal.gatherMatmul(rotated, weights: vqWeights, rhsIndices: indices, training: !useVectorCodebookKernel)
        }
        if useQ3Kernel, !config.sorted, let biases = experts.biases,
           ThreeBitQMV.handlesGather(rotated, indices: indices, scales: scales, biases: biases) {
            return ThreeBitQMV.matmul(
                rotated, indices: indices, weight: experts.weight, scales: scales, biases: biases, groupSize: config.groupSize)
        }
        return MLX.gatherQuantizedMM(
            rotated, experts.weight, scales: scales, biases: experts.biases, rhsIndices: indices,
            transpose: true, groupSize: config.groupSize, bits: config.bits, mode: config.mode, sortedIndices: config.sorted)
    }
}

extension ExpertPlan {
    struct MACaQTensorContext {
        let sanitized: [String: MLXArray]
        let sources: [ObjectIdentifier: (shard: Int, key: String)]
        let shards: [SafetensorsShard]
    }

    mutating func addMACaQExtras(
        path: String,
        experts: Int,
        macaq: MACaQSwitchLinear,
        layout: inout ExpertLayout,
        context: MACaQTensorContext
    ) throws(BasaltError) {
        let pre = try resolveMACaQTensor(path: path, suffix: "pre_scale", perExpertRank: 2, experts: experts, context: context)
        let lv = try resolveMACaQTensor(path: path, suffix: "levels", perExpertRank: 2, experts: experts, context: context)
        let cb = try resolveMACaQTensor(path: path, suffix: "codebook", perExpertRank: 3, experts: experts, context: context)
        layout.macaq = MACaQExpertLayout(
            hadamardBlock: macaq.hadamardBlock,
            preScale: pre.streamed,
            levels: lv.streamed,
            codebook: cb.streamed,
            scalesDTypeIsBFloat16: layout.scales?.dtype == .bfloat16)
        if pre.shared != nil || lv.shared != nil || cb.shared != nil {
            macaqShared[path] = MACaQSharedArrays(preScale: pre.shared, levels: lv.shared, codebook: cb.shared)
        }
    }

    private mutating func resolveMACaQTensor(
        path: String,
        suffix: String,
        perExpertRank: Int,
        experts: Int,
        context: MACaQTensorContext
    ) throws(BasaltError) -> (streamed: ExpertTensor?, shared: MLXArray?) {
        guard let array = context.sanitized["\(path).\(suffix)"] else { return (nil, nil) }
        guard let source = context.sources[ObjectIdentifier(array)] else {
            throw .inferenceError("expert streaming: \(path).\(suffix) is rewritten by the model's sanitize, so it cannot be streamed in place")
        }
        dropped[source.shard, default: []].insert(source.key)
        if array.ndim == perExpertRank, array.dim(0) == experts {
            guard let span = context.shards[source.shard].span(of: source.key),
                  span.length == Int64(array.nbytes),
                  array.nbytes % experts == 0
            else {
                throw .inferenceError("expert streaming: \(source.key) does not hold \(array.nbytes) bytes for \(experts) experts")
            }
            let tensor = ExpertTensor(
                file: source.shard, offset: span.offset, expertBytes: array.nbytes / experts,
                shape: Array(array.shape.dropFirst()), dtype: array.dtype)
            return (tensor, nil)
        }
        eval(array)
        return (nil, array)
    }
}
