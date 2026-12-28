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
    let vqLayout: MACaQVQLayout

    init(
        hadamardBlock: Int,
        preScale: ExpertTensor?,
        levels: ExpertTensor?,
        codebook: ExpertTensor?,
        scalesDTypeIsBFloat16: Bool,
        vqLayout: MACaQVQLayout = .singleU16
    ) {
        self.hadamardBlock = hadamardBlock
        self.preScale = preScale
        self.levels = levels
        self.codebook = codebook
        self.scalesDTypeIsBFloat16 = scalesDTypeIsBFloat16
        self.vqLayout = vqLayout
    }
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
    let vqLayout: MACaQVQLayout
}

final class MACaQStreamedSwitchLinear: SwitchLinear, UntracedModule {
    let store: ExpertStore
    let module: Int
    var activationDType: DType?
    var useQ3Kernel = false
    var useLearnedLevelsKernel = true
    var useVectorCodebookKernel = true

    var sharedPreScale: MLXArray? { store.macaqShared[module]?.preScale }
    var sharedLevels: MLXArray? { store.macaqShared[module]?.levels }
    var sharedCodebook: MLXArray? { store.macaqShared[module]?.codebook }

    init(store: ExpertStore, module: Int) {
        self.store = store
        self.module = module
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
        let needsOrig = sharedPreScale?.ndim == 2 && layout.macaq?.preScale == nil
        let input = StreamedForwardInput(
            module: module,
            x: x,
            indices: indices,
            sortedIndices: sortedIndices,
            quantized: true,
            needsOriginalExpertIndices: needsOrig
        )
        return store.forwardStreamed(input) { call in
            self.project(call, macaq: macaq)
        }
    }

    func supportsFusedDownReduce(topK: Int) -> Bool {
        let layout = store.layouts[module]
        guard let macaq = layout.macaq,
              let quant = layout.quantization,
              macaq.hadamardBlock == 64,
              quant.bits == 3,
              quant.groupSize == 64,
              quant.mode == .affine,
              layout.dimensions.input >= 64,
              layout.dimensions.input <= 1024,
              layout.dimensions.input.isMultiple(of: 64),
              layout.bias == nil,
              macaq.levels == nil, sharedLevels == nil,
              macaq.codebook == nil, sharedCodebook == nil,
              store.modules[module].table.capacity >= topK
        else { return false }
        return true
    }

    func fusedDownReduce(
        xGate: MLXArray,
        xUp: MLXArray,
        indices: MLXArray,
        routerWeights: MLXArray,
        sharedOut: MLXArray?,
        sharedGate: MLXArray?
    ) -> MLXArray? {
        guard supportsFusedDownReduce(topK: indices.size),
              let macaq = store.layouts[module].macaq
        else { return nil }
        let needsOrig = sharedPreScale?.ndim == 2 && macaq.preScale == nil
        let input = StreamedForwardInput(
            module: module,
            x: xGate,
            indices: indices,
            sortedIndices: false,
            quantized: true,
            needsOriginalExpertIndices: needsOrig
        ).disablingSplitDecode()
        return store.forwardStreamed(input) { call in
            self.projectFusedDownReduce(
                call, xGate: xGate, xUp: xUp,
                routerWeights: routerWeights, sharedOut: sharedOut, sharedGate: sharedGate
            )
        }
    }

    private func projectFusedDownReduce(
        _ call: StreamedProjectCall,
        xGate: MLXArray,
        xUp: MLXArray,
        routerWeights: MLXArray,
        sharedOut: MLXArray?,
        sharedGate: MLXArray?
    ) -> MLXArray {
        let layout = store.layouts[module]
        let preScale = call.experts.preScale ?? sharedPreScale ?? MLXArray.ones([layout.dimensions.input], dtype: xGate.dtype)
        let usesResidentPerExpertPre = call.experts.preScale == nil && preScale.ndim == 2
        let preIdx = (usesResidentPerExpertPre ? call.expertIndices : nil) ?? call.slotIndices
        if let scales = call.experts.scales {
            let packed = MACaQPackedWeights(weight: call.experts.weight, scales: scales, biases: call.experts.biases)
            let routing = Qwen4DecodeKernels.MoERoutingInputs(
                slotIndices: call.slotIndices, preScaleIndices: preIdx, routerWeights: routerWeights
            )
            let shared = sharedOut.map { Qwen4DecodeKernels.MoESharedInputs(output: $0, gate: sharedGate) }
            let req = Qwen4DecodeKernels.MoEDownReduceInputs(
                xGate: xGate, xUp: xUp, routing: routing, preScale: preScale, packed: packed, shared: shared
            )
            if let fused = Qwen4DecodeKernels.moeDownQ3Reduce(req) {
                return fused
            }
        }
        let act = silu(xGate) * xUp
        let downCall = StreamedProjectCall(
            x: act, experts: call.experts, slotIndices: call.slotIndices,
            expertIndices: call.expertIndices, sorted: call.sorted
        )
        let expertOut = project(downCall, macaq: layout.macaq!).squeezed(axis: -2)
        if let reduced = Qwen4FusedOps.moeReduceAddSharedGPU(
            expertOut: expertOut, weights: routerWeights, sharedOut: sharedOut, sharedGate: sharedGate
        ) {
            return reduced
        }
        let out = (expertOut.asType(.float32) * routerWeights.expandedDimensions(axis: -1)).sum(axis: -2).asType(xGate.dtype)
        guard let sharedOut else { return out }
        if let sharedGate {
            return out + sigmoid(sharedGate.asType(.float32)).asType(sharedOut.dtype) * sharedOut
        }
        return out + sharedOut
    }

    private func project(_ call: StreamedProjectCall, macaq: MACaQExpertLayout) -> MLXArray {
        let layout = store.layouts[module]
        guard let quant = layout.quantization, let scales = call.experts.scales else {
            return MLXArray.zeros(
                StreamedSwitchLinear.emptyOutputShape(x: call.x, indices: call.slotIndices, outputDims: layout.dimensions.output),
                dtype: call.x.dtype)
        }
        let input = call.x.dtype == .float32 ? activationDType.map { call.x.asType($0) } ?? call.x : call.x
        let preScale = call.experts.preScale ?? sharedPreScale ?? MLXArray.ones([layout.dimensions.input], dtype: input.dtype)
        let usesResidentPerExpertPre = call.experts.preScale == nil && preScale.ndim == 2
        let hadamardIndices = (usesResidentPerExpertPre ? call.expertIndices : nil) ?? call.slotIndices
        let hadamardExperts = usesResidentPerExpertPre ? layout.numExperts : call.experts.weight.dim(0)
        let rotated = MACaQFusedKernels.switchBlockHadamard(
            input, indices: hadamardIndices, preScale: preScale, blockSize: macaq.hadamardBlock, numExperts: hadamardExperts)
        let config = StreamQuantConfig(
            groupSize: quant.groupSize, bits: quant.bits, mode: quant.mode,
            sorted: call.sorted, vqLayout: macaq.vqLayout)
        var result = dispatchMatmul(rotated, indices: call.slotIndices, experts: call.experts, scales: scales, config: config)
        if let bias = call.experts.bias {
            result = result + MLX.expandedDimensions(bias[call.slotIndices], axis: -2)
        }
        return result.dtype == call.x.dtype ? result : result.asType(call.x.dtype)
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
            if config.vqLayout != .singleU16 {
                let cols = scales.dim(-1) * config.groupSize
                let v2Weights = VectorCodebookV2Weights(
                    codes: experts.weight, scales: scales, codebook: codebook,
                    groupSize: config.groupSize, columns: cols, layout: config.vqLayout)
                return VectorCodebookMetal.gatherMatmulV2(
                    rotated, weights: v2Weights, rhsIndices: indices, training: !useVectorCodebookKernel)
            }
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

extension MACaQStreamedSwitchLinear {
    static func validateStreamedLayout(_ layout: MACaQVQLayout, path: String) throws(BasaltError) {
        guard layout == .singleU16 else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "expert streaming does not support MACaQ VQ v2 layout '\(layout.rawValue)'; disable expert streaming or use v1 single_u16")
        }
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
        try MACaQStreamedSwitchLinear.validateStreamedLayout(macaq.vqLayout, path: path)
        if let cbArray = context.sanitized["\(path).codebook"] {
            guard (2 ... 3).contains(cbArray.ndim), cbArray.dim(-1) == VectorCodebookMetal.vectorDim else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "expert streaming only supports v1 single_u16 codebook tensors, got shape \(cbArray.shape)")
            }
        }
        if let scale = context.sanitized["\(path).pre_scale"] {
            let width = layout.dimensions.input
            guard width == macaq.preScale.shape.last else {
                throw .inferenceError("expert streaming: \(path) packed input width differs from the model")
            }
            try Self.validatePreScale(scale.shape, width: width, experts: experts)
        }
        let pre = try resolveMACaQTensor(path: path, suffix: "pre_scale", perExpertRank: 2, experts: experts, context: context)
        let lv = try resolveMACaQTensor(path: path, suffix: "levels", perExpertRank: 2, experts: experts, context: context)
        let cb = try resolveMACaQTensor(path: path, suffix: "codebook", perExpertRank: 3, experts: experts, context: context)
        layout.macaq = MACaQExpertLayout(
            hadamardBlock: macaq.hadamardBlock,
            preScale: pre.streamed,
            levels: lv.streamed,
            codebook: cb.streamed,
            scalesDTypeIsBFloat16: layout.scales?.dtype == .bfloat16,
            vqLayout: macaq.vqLayout)
        if pre.shared != nil || lv.shared != nil || cb.shared != nil {
            macaqShared[path] = MACaQSharedArrays(preScale: pre.shared, levels: lv.shared, codebook: cb.shared)
        }
    }

    static func validatePreScale(_ shape: [Int], width: Int, experts: Int) throws(BasaltError) {
        guard shape.last == width, shape.count == 1 || (shape.count == 2 && shape[0] >= experts) else {
            throw .inferenceError("expert streaming: pre_scale has shape \(shape), expected width \(width) and a shared vector or at least \(experts) rows")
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
            let perExpertBytes = array.nbytes / experts
            if suffix == "pre_scale", ExpertStreaming.keepsPreScaleResident(bytesPerExpert: perExpertBytes) {
                eval(array)
                return (nil, array)
            }
            let tensor = ExpertTensor(
                file: source.shard, offset: span.offset, expertBytes: perExpertBytes,
                shape: Array(array.shape.dropFirst()), dtype: array.dtype)
            return (tensor, nil)
        }
        eval(array)
        return (nil, array)
    }
}
