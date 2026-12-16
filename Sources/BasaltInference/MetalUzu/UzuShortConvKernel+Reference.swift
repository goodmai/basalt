import Foundation
import MLX

extension UzuShortConvKernel {
    static func normalizeInputs(
        inProj: MLXArray,
        weight: MLXArray,
        bias: MLXArray?,
        state: MLXArray?,
        config: UzuShortConvConfig
    ) -> NormalizedShortConvInputs? {
        guard config.kernelSize >= 1,
              supportedDTypes.contains(inProj.dtype),
              supportedDTypes.contains(weight.dtype),
              inProj.ndim == 2 || inProj.ndim == 3,
              inProj.size > 0,
              weight.ndim == 2
        else { return nil }
        let modelDim = weight.dim(0)
        guard modelDim > 0, weight.dim(1) == config.kernelSize else { return nil }
        if let bias {
            guard bias.ndim == 1, bias.dim(0) == modelDim, supportedDTypes.contains(bias.dtype) else { return nil }
        }
        let is2D = inProj.ndim == 2
        let inProj3D = is2D ? inProj.reshaped(1, inProj.dim(0), inProj.dim(1)) : inProj
        let batch = inProj3D.dim(0), seqLen = inProj3D.dim(1), stride = inProj3D.dim(2)
        let inProjStride = config.inProjStride ?? stride
        guard seqLen > 0, stride >= 3 * modelDim, inProjStride == stride else { return nil }
        let tapCount = config.kernelSize - 1
        let stateInfo = normalizeState(state: state, batch: batch, modelDim: modelDim, tapCount: tapCount, dtype: inProj.dtype, strideOverride: config.stateStride)
        guard let stateInfo else { return nil }
        return NormalizedShortConvInputs(
            inProj3D: inProj3D,
            state3D: stateInfo.state3D,
            batch: batch,
            seqLen: seqLen,
            modelDim: modelDim,
            inProjStride: inProjStride,
            tapCount: tapCount,
            stateStride: stateInfo.stride,
            squeezeBatchOutput: is2D,
            squeezeBatchState: is2D && stateInfo.squeeze
        )
    }

    private static func normalizeState(
        state: MLXArray?,
        batch: Int,
        modelDim: Int,
        tapCount: Int,
        dtype: DType,
        strideOverride: Int?
    ) -> (state3D: MLXArray?, stride: Int, squeeze: Bool)? {
        guard let state else {
            let stride = strideOverride ?? tapCount
            return stride >= tapCount ? (nil, stride, true) : nil
        }
        guard supportedDTypes.contains(state.dtype), state.dtype == dtype else { return nil }
        if state.ndim == 2 {
            guard batch == 1, state.dim(0) == modelDim else { return nil }
            let stride = strideOverride ?? state.dim(1)
            guard state.dim(1) == stride, stride >= tapCount else { return nil }
            return (state.reshaped(1, modelDim, stride), stride, true)
        }
        guard state.ndim == 3, state.dim(0) == batch, state.dim(1) == modelDim else { return nil }
        let stride = strideOverride ?? state.dim(2)
        guard state.dim(2) == stride, stride >= tapCount else { return nil }
        return (state, stride, false)
    }

    static func formatOutput(out: MLXArray, stateOut: MLXArray, norm: NormalizedShortConvInputs) -> UzuShortConvOutput {
        let finalOut = norm.squeezeBatchOutput ? out.reshaped(norm.seqLen, norm.modelDim) : out
        let finalState: MLXArray
        if norm.stateStride == 0 {
            let shape = norm.squeezeBatchState ? [norm.modelDim, 0] : [norm.batch, norm.modelDim, 0]
            finalState = MLXArray.zeros(shape, dtype: out.dtype)
        } else {
            finalState = norm.squeezeBatchState ? stateOut.reshaped(norm.modelDim, norm.stateStride) : stateOut
        }
        return UzuShortConvOutput(output: finalOut, nextState: finalState)
    }
}

extension UzuShortConvKernel {
    public static func referenceShortConv(
        inProj: MLXArray,
        weight: MLXArray,
        bias: MLXArray?,
        state: MLXArray?,
        config: UzuShortConvConfig
    ) -> UzuShortConvOutput {
        let is2D = inProj.ndim == 2
        let in3D = (is2D ? inProj.reshaped(1, inProj.dim(0), inProj.dim(1)) : inProj).asType(.float32)
        let batch = in3D.dim(0), seqLen = in3D.dim(1), d = weight.dim(0), k = config.kernelSize
        let tapCount = max(0, k - 1)
        let stateStride = config.stateStride ?? tapCount
        let pre = in3D[0..., 0..., 0 ..< d]
        let post = in3D[0..., 0..., d ..< (2 * d)]
        let xIn = in3D[0..., 0..., (2 * d) ..< (3 * d)]
        let gatedX = xIn * pre
        let priorSeq: MLXArray
        if tapCount > 0 {
            if let state {
                let s3 = (state.ndim == 2 ? state.reshaped(1, d, state.dim(1)) : state).asType(.float32)
                priorSeq = s3[0..., 0..., 0 ..< tapCount].transposed(0, 2, 1)
            } else {
                priorSeq = MLXArray.zeros([batch, tapCount, d], dtype: .float32)
            }
        } else {
            priorSeq = MLXArray.zeros([batch, 0, d], dtype: .float32)
        }
        let padded = concatenated([priorSeq, gatedX], axis: 1)
        let wF = weight.asType(.float32)
        var acc = bias.map { $0.asType(.float32).reshaped(1, 1, d) } ?? MLXArray.zeros([batch, seqLen, d], dtype: .float32)
        for tap in 0 ..< k {
            acc = acc + padded[0..., tap ..< (tap + seqLen), 0...] * wF[0..., tap].reshaped(1, 1, d)
        }
        let out = (acc * post).asType(inProj.dtype)
        let finalOut = is2D ? out.reshaped(seqLen, d) : out
        let nextSeq = tapCount > 0 ? padded[0..., seqLen ..< (seqLen + tapCount), 0...].transposed(0, 2, 1) : MLXArray.zeros([batch, d, 0], dtype: .float32)
        let paddedState = stateStride > tapCount
            ? concatenated([nextSeq, MLXArray.zeros([batch, d, stateStride - tapCount], dtype: .float32)], axis: 2)
            : nextSeq
        let typedState = paddedState.asType(inProj.dtype)
        let finalState = (is2D && (state == nil || state?.ndim == 2)) ? typedState.reshaped(d, stateStride) : typedState
        return UzuShortConvOutput(output: finalOut, nextState: finalState)
    }

    public static func referenceDecodeRing(
        inProj: MLXArray,
        weight: MLXArray,
        bias: MLXArray?,
        ringState: MLXArray,
        config: UzuShortConvConfig
    ) -> UzuShortConvOutput {
        let is2D = inProj.ndim == 2
        let d = weight.dim(0), k = config.kernelSize, tapCount = max(0, k - 1)
        let r3 = (ringState.ndim == 2 ? ringState.reshaped(1, d, ringState.dim(1)) : ringState).asType(.float32)
        let cap = r3.dim(2)
        let slot = ((config.ringOffset % cap) + cap) % cap
        var chronoTaps: [MLXArray] = []
        for tap in 0 ..< tapCount {
            let idx = (slot + cap - tapCount + tap) % cap
            chronoTaps.append(r3[0..., 0..., idx ..< (idx + 1)])
        }
        let linearState = tapCount > 0 ? concatenated(chronoTaps, axis: 2).asType(inProj.dtype) : nil
        let step = referenceShortConv(
            inProj: inProj, weight: weight, bias: bias, state: linearState,
            config: UzuShortConvConfig(kernelSize: k, inProjStride: config.inProjStride, stateStride: tapCount, useMetal: false)
        )
        let in3D = (is2D ? inProj.reshaped(1, inProj.dim(0), inProj.dim(1)) : inProj).asType(.float32)
        let gatedX = (in3D[0..., 0, (2 * d) ..< (3 * d)] * in3D[0..., 0, 0 ..< d]).reshaped(r3.dim(0), d, 1)
        var slots: [MLXArray] = []
        for s in 0 ..< cap {
            slots.append(s == slot ? gatedX : r3[0..., 0..., s ..< (s + 1)])
        }
        let nextRing = concatenated(slots, axis: 2).asType(inProj.dtype)
        let finalState = (is2D && ringState.ndim == 2) ? nextRing.reshaped(d, cap) : nextRing
        return UzuShortConvOutput(output: step.output, nextState: finalState)
    }

    public static func referenceSeparableCausalConv(
        input: MLXArray,
        coefficientDeltas: MLXArray,
        weight: MLXArray,
        bias: MLXArray?,
        groupSize: Int
    ) -> MLXArray {
        let is2D = input.ndim == 2
        let x3 = (is2D ? input.reshaped(1, input.dim(0), input.dim(1)) : input).asType(.float32)
        let c3 = (is2D ? coefficientDeltas.reshaped(1, coefficientDeltas.dim(0), coefficientDeltas.dim(1)) : coefficientDeltas).asType(.float32)
        let batch = x3.dim(0), seqLen = x3.dim(1), d = x3.dim(2), k = weight.dim(1)
        let numGroups = d / groupSize
        let wF = weight.asType(.float32)
        var acc = bias.map { $0.asType(.float32).reshaped(1, 1, d) } ?? MLXArray.zeros([batch, seqLen, d], dtype: .float32)
        for back in 0 ..< min(k, seqLen) {
            let shiftedX = back == 0
                ? x3
                : concatenated([MLXArray.zeros([batch, back, d], dtype: .float32), x3[0..., 0 ..< (seqLen - back), 0...]], axis: 1)
            let wTap = wF[0..., k - 1 - back].reshaped(1, 1, d)
            let deltaG = c3[0..., 0..., (back * numGroups) ..< ((back + 1) * numGroups)]
            let deltaExpanded = broadcast(deltaG.reshaped(batch, seqLen, numGroups, 1), to: [batch, seqLen, numGroups, groupSize])
                .reshaped(batch, seqLen, d)
            acc = acc + (wTap + deltaExpanded) * shiftedX
        }
        let out = acc.asType(input.dtype)
        return is2D ? out.reshaped(seqLen, d) : out
    }
}
