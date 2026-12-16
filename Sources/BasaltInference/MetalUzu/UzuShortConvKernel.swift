import Foundation
import MLX

public struct UzuShortConvConfig: Sendable {
    public let kernelSize: Int
    public let inProjStride: Int?
    public let stateStride: Int?
    public let ringOffset: Int
    public let useMetal: Bool

    public init(
        kernelSize: Int,
        inProjStride: Int? = nil,
        stateStride: Int? = nil,
        ringOffset: Int = 0,
        useMetal: Bool = true
    ) {
        self.kernelSize = kernelSize
        self.inProjStride = inProjStride
        self.stateStride = stateStride
        self.ringOffset = ringOffset
        self.useMetal = useMetal
    }
}

public struct UzuShortConvOutput {
    public let output: MLXArray
    public let nextState: MLXArray

    public init(output: MLXArray, nextState: MLXArray) {
        self.output = output
        self.nextState = nextState
    }
}

private struct NormalizedShortConvInputs {
    let inProj3D: MLXArray
    let state3D: MLXArray?
    let batch: Int
    let seqLen: Int
    let modelDim: Int
    let inProjStride: Int
    let tapCount: Int
    let stateStride: Int
    let squeezeBatchOutput: Bool
    let squeezeBatchState: Bool
}

public enum UzuShortConvKernel {
    public static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]

    private static let packKernel = MLXFast.metalKernel(
        name: "uzu_short_conv_pack",
        inputNames: ["state_in", "in_proj", "dims"],
        outputNames: ["padded"],
        source: UzuShortConvMSL.packSource,
        header: UzuShortConvMSL.header,
        ensureRowContiguous: true
    )

    private static let prefillKernel = MLXFast.metalKernel(
        name: "uzu_short_conv_prefill",
        inputNames: ["padded", "in_proj", "w", "b", "dims"],
        outputNames: ["out", "next_state"],
        source: UzuShortConvMSL.prefillSource,
        header: UzuShortConvMSL.header,
        ensureRowContiguous: true
    )

    private static let decodeKernel = MLXFast.metalKernel(
        name: "uzu_short_conv_decode",
        inputNames: ["in_proj", "w", "b", "state_in", "dims"],
        outputNames: ["out", "next_state"],
        source: UzuShortConvMSL.decodeSource,
        header: UzuShortConvMSL.header,
        ensureRowContiguous: true
    )

    private static let decodeRingKernel = MLXFast.metalKernel(
        name: "uzu_short_conv_decode_ring",
        inputNames: ["in_proj", "w", "b", "state_in", "dims"],
        outputNames: ["out", "next_state"],
        source: UzuShortConvMSL.decodeRingSource,
        header: UzuShortConvMSL.header,
        ensureRowContiguous: true
    )

    private static let separableKernel = MLXFast.metalKernel(
        name: "uzu_separable_causal_conv",
        inputNames: ["x", "coeff_deltas", "w", "b", "dims"],
        outputNames: ["output"],
        source: UzuShortConvMSL.separableCausalConvSource,
        header: UzuShortConvMSL.header,
        ensureRowContiguous: true
    )

    public static func decode(
        inProj: MLXArray,
        weight: MLXArray,
        bias: MLXArray? = nil,
        state: MLXArray? = nil,
        config: UzuShortConvConfig
    ) -> UzuShortConvOutput {
        guard let norm = normalizeInputs(inProj: inProj, weight: weight, bias: bias, state: state, config: config),
              config.useMetal,
              Device.defaultDevice() == .gpu
        else {
            return referenceShortConv(inProj: inProj, weight: weight, bias: bias, state: state, config: config)
        }
        if norm.seqLen != 1 {
            return prefill(inProj: inProj, weight: weight, bias: bias, state: state, config: config)
        }
        let dummyState = MLXArray.zeros([1], dtype: inProj.dtype)
        let dummyBias = MLXArray.zeros([1], dtype: weight.dtype)
        let stateOutShape = [norm.batch, norm.modelDim, max(1, norm.stateStride)]
        let dims = MLXArray([
            Int32(norm.modelDim), Int32(config.kernelSize), Int32(norm.inProjStride),
            Int32(norm.stateStride), Int32(norm.batch), 0, 0, 0,
        ])
        let tgX = min(256, max(1, norm.modelDim))
        let gridX = ((norm.modelDim + tgX - 1) / tgX) * tgX
        let stateInput = norm.state3D.flatMap { $0.size > 0 ? $0 : nil }
        let outputs = decodeKernel(
            [norm.inProj3D.reshaped(norm.batch, norm.inProjStride), weight, bias ?? dummyBias, stateInput ?? dummyState, dims],
            template: [("T", inProj.dtype), ("HAS_BIAS", bias != nil), ("HAS_STATE", stateInput != nil)],
            grid: (gridX, norm.batch, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[norm.batch, norm.modelDim], stateOutShape],
            outputDTypes: [inProj.dtype, inProj.dtype]
        )
        return formatOutput(out: outputs[0].reshaped(norm.batch, 1, norm.modelDim), stateOut: outputs[1], norm: norm)
    }

    public static func decodeRing(
        inProj: MLXArray,
        weight: MLXArray,
        bias: MLXArray? = nil,
        ringState: MLXArray,
        config: UzuShortConvConfig
    ) -> UzuShortConvOutput {
        guard let norm = normalizeInputs(inProj: inProj, weight: weight, bias: bias, state: ringState, config: config),
              norm.seqLen == 1,
              norm.stateStride >= max(1, norm.tapCount),
              config.useMetal,
              Device.defaultDevice() == .gpu,
              let ring3D = norm.state3D
        else {
            return referenceDecodeRing(inProj: inProj, weight: weight, bias: bias, ringState: ringState, config: config)
        }
        let cap = norm.stateStride
        let slot = ((config.ringOffset % cap) + cap) % cap
        let dummyBias = MLXArray.zeros([1], dtype: weight.dtype)
        let dims = MLXArray([
            Int32(norm.modelDim), Int32(config.kernelSize), Int32(norm.inProjStride),
            Int32(cap), Int32(slot), Int32(norm.batch), 0, 0,
        ])
        let tgX = min(256, max(1, norm.modelDim))
        let gridX = ((norm.modelDim + tgX - 1) / tgX) * tgX
        let outputs = decodeRingKernel(
            [norm.inProj3D.reshaped(norm.batch, norm.inProjStride), weight, bias ?? dummyBias, ring3D, dims],
            template: [("T", inProj.dtype), ("HAS_BIAS", bias != nil)],
            grid: (gridX, norm.batch, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[norm.batch, norm.modelDim], [norm.batch, norm.modelDim, cap]],
            outputDTypes: [inProj.dtype, inProj.dtype]
        )
        return formatOutput(out: outputs[0].reshaped(norm.batch, 1, norm.modelDim), stateOut: outputs[1], norm: norm)
    }

    public static func prefill(
        inProj: MLXArray,
        weight: MLXArray,
        bias: MLXArray? = nil,
        state: MLXArray? = nil,
        config: UzuShortConvConfig
    ) -> UzuShortConvOutput {
        guard let norm = normalizeInputs(inProj: inProj, weight: weight, bias: bias, state: state, config: config),
              config.useMetal,
              Device.defaultDevice() == .gpu
        else {
            return referenceShortConv(inProj: inProj, weight: weight, bias: bias, state: state, config: config)
        }
        let dummyState = MLXArray.zeros([1], dtype: inProj.dtype)
        let dummyBias = MLXArray.zeros([1], dtype: weight.dtype)
        let packDims = MLXArray([
            Int32(norm.modelDim), Int32(norm.seqLen), Int32(norm.inProjStride),
            Int32(norm.stateStride), Int32(norm.tapCount), Int32(norm.batch), 0, 0,
        ])
        let tgX = min(256, max(1, norm.modelDim))
        let gridX = ((norm.modelDim + tgX - 1) / tgX) * tgX
        let stateInput = norm.state3D.flatMap { $0.size > 0 ? $0 : nil }
        let padded = packKernel(
            [stateInput ?? dummyState, norm.inProj3D, packDims],
            template: [("T", inProj.dtype), ("HAS_STATE", stateInput != nil)],
            grid: (gridX, norm.tapCount + norm.seqLen, norm.batch),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[norm.batch, norm.tapCount + norm.seqLen, norm.modelDim]],
            outputDTypes: [inProj.dtype]
        )[0]
        let prefillDims = MLXArray([
            Int32(norm.modelDim), Int32(norm.seqLen), Int32(config.kernelSize),
            Int32(norm.inProjStride), Int32(norm.stateStride), Int32(norm.batch), 0, 0,
        ])
        let stateOutShape = [norm.batch, norm.modelDim, max(1, norm.stateStride)]
        let outputs = prefillKernel(
            [padded, norm.inProj3D, weight, bias ?? dummyBias, prefillDims],
            template: [("T", inProj.dtype), ("HAS_BIAS", bias != nil)],
            grid: (gridX, norm.seqLen + norm.tapCount, norm.batch),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[norm.batch, norm.seqLen, norm.modelDim], stateOutShape],
            outputDTypes: [inProj.dtype, inProj.dtype]
        )
        return formatOutput(out: outputs[0], stateOut: outputs[1], norm: norm)
    }
}

extension UzuShortConvKernel {
    public static func separableCausalConv(
        input: MLXArray,
        coefficientDeltas: MLXArray,
        weight: MLXArray,
        bias: MLXArray? = nil,
        groupSize: Int,
        useMetal: Bool = true
    ) -> MLXArray {
        guard useMetal,
              Device.defaultDevice() == .gpu,
              supportedDTypes.contains(input.dtype),
              supportedDTypes.contains(coefficientDeltas.dtype),
              supportedDTypes.contains(weight.dtype),
              input.ndim == 2 || input.ndim == 3,
              input.ndim == coefficientDeltas.ndim,
              input.size > 0,
              weight.ndim == 2,
              groupSize > 0
        else {
            return referenceSeparableCausalConv(
                input: input, coefficientDeltas: coefficientDeltas, weight: weight, bias: bias, groupSize: groupSize
            )
        }
        let is2D = input.ndim == 2
        let x3D = is2D ? input.reshaped(1, input.dim(0), input.dim(1)) : input
        let c3D = is2D ? coefficientDeltas.reshaped(1, coefficientDeltas.dim(0), coefficientDeltas.dim(1)) : coefficientDeltas
        let batch = x3D.dim(0), seqLen = x3D.dim(1), modelDim = x3D.dim(2)
        let kernelSize = weight.dim(1), coeffStride = c3D.dim(2)
        guard modelDim > 0, kernelSize > 0, modelDim.isMultiple(of: groupSize),
              c3D.dim(0) == batch, c3D.dim(1) == seqLen,
              coeffStride >= kernelSize * (modelDim / groupSize),
              weight.dim(0) == modelDim,
              bias.map({ $0.ndim == 1 && $0.dim(0) == modelDim && supportedDTypes.contains($0.dtype) }) ?? true
        else {
            return referenceSeparableCausalConv(
                input: input, coefficientDeltas: coefficientDeltas, weight: weight, bias: bias, groupSize: groupSize
            )
        }
        let dummyBias = MLXArray.zeros([1], dtype: weight.dtype)
        let dims = MLXArray([
            Int32(modelDim), Int32(seqLen), Int32(kernelSize),
            Int32(groupSize), Int32(coeffStride), Int32(batch), 0, 0,
        ])
        let tgX = min(128, max(1, modelDim))
        let gridX = ((modelDim + tgX - 1) / tgX) * tgX
        let out = separableKernel(
            [x3D, c3D, weight, bias ?? dummyBias, dims],
            template: [("T", input.dtype), ("HAS_BIAS", bias != nil)],
            grid: (gridX, seqLen, batch),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[batch, seqLen, modelDim]],
            outputDTypes: [input.dtype]
        )[0]
        return is2D ? out.reshaped(seqLen, modelDim) : out
    }
}
