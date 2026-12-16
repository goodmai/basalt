import Foundation
import MLX
import MLXNN

package final class Qwen4RMSNorm: Module, UnaryLayer {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let eps: Float
    let groupSize: Int?

    package init(dimensions: Int, groupSize: Int? = nil, eps: Float = 1e-6) {
        self.eps = eps
        self.groupSize = groupSize
        self._weight.wrappedValue = MLXArray.zeros([dimensions])
        super.init()
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        Qwen4FusedOps.rmsNormGPU(x, weight: weight, groupSize: groupSize, eps: eps) ?? referenceForward(x)
    }

    package func referenceForward(_ x: MLXArray) -> MLXArray {
        var fp = x.asType(.float32)
        if let groupSize {
            let prefix = Array(fp.shape.dropLast())
            let groups = fp.dim(-1) / groupSize
            fp = fp.reshaped(prefix + [groups, groupSize])
            let inv = rsqrt((fp * fp).mean(axis: -1, keepDims: true) + eps)
            fp = (fp * inv).reshaped(x.shape)
        } else {
            let inv = rsqrt((fp * fp).mean(axis: -1, keepDims: true) + eps)
            fp = fp * inv
        }
        let scaled = fp * (1.0 + weight.asType(.float32))
        return scaled.asType(x.dtype)
    }
}

package final class Qwen4RMSNormGated: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let eps: Float
    let useSigmoid: Bool

    package init(dimensions: Int, eps: Float = 1e-6, activation: String = "silu") {
        self.eps = eps
        self.useSigmoid = activation == "sigmoid"
        self._weight.wrappedValue = MLXArray.ones([dimensions])
        super.init()
    }

    package func callAsFunction(_ x: MLXArray, gate: MLXArray) -> MLXArray {
        Qwen4FusedOps.rmsNormGatedGPU(x, gate: gate, weight: weight, eps: eps, useSigmoid: useSigmoid)
            ?? referenceForward(x, gate: gate)
    }

    package func referenceForward(_ x: MLXArray, gate: MLXArray) -> MLXArray {
        let fp = x.asType(.float32)
        let inv = rsqrt((fp * fp).mean(axis: -1, keepDims: true) + eps)
        let normed = (fp * inv).asType(x.dtype) * weight
        let gateFP = gate.asType(.float32)
        let activated = useSigmoid ? sigmoid(gateFP) : silu(gateFP)
        return (normed.asType(.float32) * activated).asType(x.dtype)
    }
}

package final class Qwen4GatedResidual: Module {
    let hcCount: Int
    let hiddenSize: Int

    @ModuleInfo(key: "hc_norm") var hcNorm: Qwen4RMSNorm
    @ModuleInfo(key: "input_mix_weight_down") var inputMixWeightDown: Linear
    @ModuleInfo(key: "input_mix_weight_up") var inputMixWeightUp: Linear
    @ModuleInfo(key: "block_inject_weight") var blockInjectWeight: Linear?

    package init(_ config: Qwen4Configuration, useCombine: Bool = true) {
        self.hcCount = config.hcCount
        self.hiddenSize = config.hiddenSize
        let hcHidden = hcCount * hiddenSize
        self._hcNorm.wrappedValue = Qwen4RMSNorm(
            dimensions: hcHidden,
            groupSize: hiddenSize,
            eps: config.rmsNormEps
        )
        self._inputMixWeightDown.wrappedValue = Linear(hcHidden, config.hcLowrank, bias: false)
        self._inputMixWeightUp.wrappedValue = Linear(config.hcLowrank, hcHidden, bias: false)
        if useCombine {
            self._blockInjectWeight.wrappedValue = Linear(hcHidden, hcCount, bias: false)
        }
        super.init()
    }

    package func mixOnly(_ hyperInput: MLXArray) -> MLXArray {
        if let fused = fusedDecodeMix(hyperInput, includeInjection: false) {
            return fused.mixed
        }
        let normed = hcNorm(hyperInput)
        return mixFromNormed(normed, batch: hyperInput.dim(0), seqLen: hyperInput.dim(1))
    }

    package func mix(_ hyperInput: MLXArray) -> (mixed: MLXArray, injectionWeights: MLXArray?) {
        if let fused = fusedDecodeMix(hyperInput, includeInjection: true) {
            return fused
        }
        let b = hyperInput.dim(0)
        let s = hyperInput.dim(1)
        let normed = hcNorm(hyperInput)
        let scale = 1.0 / Float(hcCount)
        let mixed = mixFromNormed(normed, batch: b, seqLen: s)
        let injection = blockInjectWeight.map {
            let injIn = $0(normed)
            return Qwen4FusedOps.scaledTwoSigmoidGPU(injIn, scale: scale) ?? (2.0 * sigmoid(injIn * scale))
        }
        return (mixed, injection)
    }

    package func mixRawInjection(_ hyperInput: MLXArray) -> (mixed: MLXArray, rawInjection: MLXArray?) {
        if let fused = fusedDecodeMix(hyperInput, includeInjection: true, activateInjection: false) {
            return (fused.mixed, fused.injectionWeights)
        }
        let b = hyperInput.dim(0)
        let s = hyperInput.dim(1)
        let normed = hcNorm(hyperInput)
        let mixed = mixFromNormed(normed, batch: b, seqLen: s)
        let rawInjection = blockInjectWeight.map { $0(normed) }
        return (mixed, rawInjection)
    }

    private func fusedDecodeMix(
        _ hyperInput: MLXArray,
        includeInjection: Bool,
        activateInjection: Bool = true
    ) -> (mixed: MLXArray, injectionWeights: MLXArray?)? {
        guard !training,
              hyperInput.ndim == 3, hyperInput.dim(0) == 1, hyperInput.dim(1) == 1,
              let down = inputMixWeightDown as? MACaQQuantizedLinear,
              let up = inputMixWeightUp as? MACaQQuantizedLinear,
              Self.isFusedDecodeQ4(down), Self.isFusedDecodeQ4(up),
              let normStep = hcNormAndRotate(hyperInput, downPreScale: down.preScale, includeInjection: includeInjection)
        else { return nil }
        let scale = 1.0 / Float(hcCount)
        let downIn = MLX.quantizedMM(
            normStep.rotated, down.weight, scales: down.scales, biases: down.biases,
            transpose: true, groupSize: down.groupSize, bits: down.bits, mode: down.mode
        )
        guard let mixed = hcUpAndMix(downIn: downIn, up: up, normed: normStep.normed, scale: scale) else {
            return nil
        }
        let injection = resolveFusedInjection(
            normed: normStep.normed,
            fusedRaw: normStep.rawInjection,
            includeInjection: includeInjection,
            activateInjection: activateInjection,
            scale: scale
        )
        return (mixed, injection)
    }

    private func hcNormAndRotate(
        _ hyperInput: MLXArray,
        downPreScale: MLXArray,
        includeInjection: Bool
    ) -> (normed: MLXArray, rotated: MLXArray, rawInjection: MLXArray?)? {
        guard let nr = Qwen4DecodeKernels.hcNormAndWHT(
            hyperInput, normWeight: hcNorm.weight, preScale: downPreScale,
            hcCount: hcCount, hiddenSize: hiddenSize, eps: hcNorm.eps
        ) else { return nil }
        return (nr.normed, nr.rotated, nil)
    }

    private func hcUpAndMix(
        downIn: MLXArray,
        up: MACaQQuantizedLinear,
        normed: MLXArray,
        scale: Float
    ) -> MLXArray? {
        let upView = Qwen4DenseProjView(
            preScale: up.preScale,
            packed: MACaQPackedWeights(weight: up.weight, scales: up.scales, biases: up.biases)
        )
        if let fusedMix = Qwen4TierB2Kernels.hcUpMixQ4(Qwen4HCUpMixInputs(
            downIn: downIn, up: upView, normed: normed, hcCount: hcCount, hiddenSize: hiddenSize
        )) {
            return fusedMix
        }
        guard let upRot = Qwen4DecodeKernels.siluScaleAndWHT(downIn, preScale: up.preScale, scale: scale) else {
            return nil
        }
        let upRaw = MLX.quantizedMM(
            upRot, up.weight, scales: up.scales, biases: up.biases,
            transpose: true, groupSize: up.groupSize, bits: up.bits, mode: up.mode
        )
        return Qwen4FusedGatedOpsKernel.gatedResidualMix(streams: normed, logits: upRaw, hcCount: hcCount, hiddenSize: hiddenSize)
            ?? Qwen4FusedOps.hcMixReduceGPU(upRaw: upRaw, normed: normed, hcCount: hcCount, hiddenSize: hiddenSize)
    }

    private func resolveFusedInjection(
        normed: MLXArray,
        fusedRaw: MLXArray?,
        includeInjection: Bool,
        activateInjection: Bool,
        scale: Float
    ) -> MLXArray? {
        guard includeInjection else { return nil }
        let rawIn: MLXArray
        if let fusedRaw {
            rawIn = fusedRaw
        } else if let inj = blockInjectWeight {
            rawIn = inj(normed)
        } else {
            return nil
        }
        return activateInjection
            ? (Qwen4FusedOps.scaledTwoSigmoidGPU(rawIn, scale: scale) ?? (2.0 * sigmoid(rawIn * scale)))
            : rawIn
    }

    private func mixFromNormed(_ normed: MLXArray, batch b: Int, seqLen s: Int) -> MLXArray {
        let scale = 1.0 / Float(hcCount)
        let downIn = inputMixWeightDown(normed)
        let down = Qwen4FusedOps.siluScaleGPU(downIn, scale: scale) ?? silu(downIn * scale)
        let upRaw = inputMixWeightUp(down)
        return Qwen4FusedGatedOpsKernel.gatedResidualMix(streams: normed, logits: upRaw, hcCount: hcCount, hiddenSize: hiddenSize)
            ?? Qwen4FusedOps.hcMixReduceGPU(upRaw: upRaw, normed: normed, hcCount: hcCount, hiddenSize: hiddenSize)
            ?? (sigmoid(upRaw).reshaped(b, s, hcCount, hiddenSize) * normed.reshaped(b, s, hcCount, hiddenSize)).mean(axis: -2)
    }
}

package final class Qwen4MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    package init(hiddenSize: Int, intermediateSize: Int) {
        self._gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
        super.init()
    }

    package convenience init(_ config: Qwen4Configuration) {
        self.init(hiddenSize: config.hiddenSize, intermediateSize: config.intermediateSize)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        if let fused = fusedDecodeForward(x) { return fused }
        let gate = gateProj(x)
        let up = upProj(x)
        let activated = training
            ? (silu(gate) * up)
            : (Qwen4FusedGatedOpsKernel.gatedActMul(gate: gate, value: up) ?? compiledQwen4SiluProduct(gate, up))
        return downProj(activated)
    }

    private func fusedDecodeForward(_ x: MLXArray) -> MLXArray? {
        fusedDecodeWithSharedGate(x, sharedGate: nil)?.output
    }

    package func fusedDecodeWithSharedGate(
        _ x: MLXArray,
        sharedGate: Linear?
    ) -> (output: MLXArray, gateLogit: MLXArray?)? {
        guard !training, x.size == x.dim(-1),
              let dp = downProj as? MACaQQuantizedLinear,
              Self.isFusedDecodeQ4(dp),
              dp.shape.1 == 512
        else { return nil }
        let (gateOut, upOut, gateLogit): (MLXArray, MLXArray, MLXArray?)
        if let gp = gateProj as? MACaQQuantizedLinear,
           let up = upProj as? MACaQQuantizedLinear,
           Self.isFusedDecodeQ4(gp), Self.isFusedDecodeQ4(up),
           let pre = Qwen4TierB2Kernels.dualWHT64Gate(
               x,
               preA: gp.preScale,
               preB: up.preScale,
               gateWeight: sharedGate.flatMap { type(of: $0) == Linear.self && $0.bias == nil ? $0.weight : nil }
           )
        {
            gateOut = MLX.quantizedMM(
                pre.rotA, gp.weight, scales: gp.scales, biases: gp.biases,
                transpose: true, groupSize: gp.groupSize, bits: gp.bits, mode: gp.mode
            )
            upOut = MLX.quantizedMM(
                pre.rotB, up.weight, scales: up.scales, biases: up.biases,
                transpose: true, groupSize: up.groupSize, bits: up.bits, mode: up.mode
            )
            gateLogit = pre.gate ?? sharedGate?(x)
        } else {
            gateOut = gateProj(x)
            upOut = upProj(x)
            gateLogit = sharedGate?(x)
        }
        let pD = MACaQPackedWeights(weight: dp.weight, scales: dp.scales, biases: dp.biases)
        guard let out = Qwen4DecodeKernels.siluMulWHTQMV4(gate: gateOut, up: upOut, preScale: dp.preScale, packed: pD) else {
            return nil
        }
        return (out, gateLogit)
    }

    private static func isFusedDecodeQ4(_ layer: MACaQQuantizedLinear) -> Bool {
        layer.bits == 4 && layer.groupSize == 64 && layer.mode == .affine && layer.hadamardBlock == 64
            && layer.bias == nil && layer.rowScale == nil && layer.levels == nil
            && layer.codebook == nil && layer.activationMode == .fp16 && layer.biases != nil
    }
}

package struct Qwen4RotaryEmbedding: Sendable {
    let rotaryDim: Int
    let base: Float
    let mropeSection: [Int]
    let mropeInterleaved: Bool
    private let invFreqValues: [Float]

    package init(_ config: Qwen4Configuration) {
        self.rotaryDim = config.rotaryDim
        self.base = config.ropeParameters.ropeTheta
        self.mropeSection = config.ropeParameters.mropeSection
        self.mropeInterleaved = config.ropeParameters.mropeInterleaved
        let dim = Float(rotaryDim)
        let theta = Double(config.ropeParameters.ropeTheta)
        self.invFreqValues = stride(from: 0, to: rotaryDim, by: 2).map { i in
            Float(1.0 / pow(theta, Double(i) / Double(dim)))
        }
    }

    package func cosSin(positions: MLXArray, dtype: DType) -> (cos: MLXArray, sin: MLXArray) {
        let invFreq = MLXArray(invFreqValues)
        if positions.ndim <= 2 {
            let pos2 = positions.ndim == 1 ? positions.reshaped(1, positions.dim(0)) : positions
            let freqs = pos2.expandedDimensions(axis: -1).asType(.float32) * invFreq
            let cosFlat = MLX.cos(freqs)
            let sinFlat = MLX.sin(freqs)
            return (
                concatenated([cosFlat, cosFlat], axis: -1).asType(dtype),
                concatenated([sinFlat, sinFlat], axis: -1).asType(dtype)
            )
        }
        let pos3 = normalizePositions(positions)
        let freqs = pos3.expandedDimensions(axis: -1).asType(.float32) * invFreq
        let cosVal = recompose(MLX.cos(freqs))
        let sinVal = recompose(MLX.sin(freqs))
        return (cosVal.asType(dtype), sinVal.asType(dtype))
    }

    package static func apply(to x: MLXArray, cos: MLXArray, sin: MLXArray, unsqueezeAxis: Int) -> MLXArray {
        let c = cos.expandedDimensions(axis: unsqueezeAxis)
        let s = sin.expandedDimensions(axis: unsqueezeAxis)
        let dim = c.dim(-1)
        let xRope = x[.ellipsis, ..<dim]
        let half = dim / 2
        let rotated: MLXArray
        if half > 0 && dim == half * 2 && x.size > 0 {
            rotated = compiledQwen4Rope([
                xRope[.ellipsis, ..<half], xRope[.ellipsis, half...],
                c[.ellipsis, ..<half], c[.ellipsis, half...],
                s[.ellipsis, ..<half], s[.ellipsis, half...],
            ])[0]
        } else {
            rotated = (xRope * c) + (rotateHalf(xRope) * s)
        }
        if dim >= x.dim(-1) {
            return rotated
        }
        return concatenated([rotated, x[.ellipsis, dim...]], axis: -1)
    }

    package static func rotateHalf(_ x: MLXArray) -> MLXArray {
        let half = x.dim(-1) / 2
        return concatenated([-x[.ellipsis, half...], x[.ellipsis, ..<half]], axis: -1)
    }

    private func normalizePositions(_ positions: MLXArray) -> MLXArray {
        if positions.ndim == 1 {
            return broadcast(positions.reshaped(1, 1, positions.dim(0)), to: [3, 1, positions.dim(0)])
        }
        if positions.ndim == 2 {
            return broadcast(positions.expandedDimensions(axis: 0), to: [3, positions.dim(0), positions.dim(1)])
        }
        if positions.dim(0) == 1 {
            return broadcast(positions, to: [3, positions.dim(1), positions.dim(2)])
        }
        return positions
    }

    private func recompose(_ gridFreqs: MLXArray) -> MLXArray {
        let tFreq = gridFreqs[0]
        let hFreq = gridFreqs[1]
        let wFreq = gridFreqs[2]
        let halfDim = tFreq.dim(-1)
        guard mropeSection.count >= 3, mropeInterleaved else {
            return concatenated([tFreq, tFreq], axis: -1)
        }
        let hLen = min(mropeSection[1] * 3, halfDim)
        let wLen = min(mropeSection[2] * 3, halfDim)
        var cols: [MLXArray] = []
        cols.reserveCapacity(halfDim)
        for i in 0 ..< halfDim {
            let source: MLXArray
            if i < hLen && i % 3 == 1 {
                source = hFreq[.ellipsis, i ..< (i + 1)]
            } else if i < wLen && i % 3 == 2 {
                source = wFreq[.ellipsis, i ..< (i + 1)]
            } else {
                source = tFreq[.ellipsis, i ..< (i + 1)]
            }
            cols.append(source)
        }
        let merged = cols.count == 1 ? cols[0] : concatenated(cols, axis: -1)
        return concatenated([merged, merged], axis: -1)
    }
}

private let compiledQwen4SiluProduct: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(shapeless: true) { gate, up in
    silu(gate) * up
}

private let compiledQwen4Rope: @Sendable ([MLXArray]) -> [MLXArray] = compile(shapeless: true) { args in
    let (xLo, xHi, cLo, cHi, sLo, sHi) = (args[0], args[1], args[2], args[3], args[4], args[5])
    return [concatenated([xLo * cLo - xHi * sLo, xHi * cHi + xLo * sHi], axis: -1)]
}

package let compiledQwen4MulSigmoid: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(shapeless: true) { out, gate in
    out * sigmoid(gate)
}

extension Qwen4GatedResidual {
    private static func isFusedDecodeQ4(_ layer: MACaQQuantizedLinear) -> Bool {
        layer.bits == 4 && layer.groupSize == 64 && layer.mode == .affine && layer.hadamardBlock == 64
            && layer.bias == nil && layer.rowScale == nil && layer.levels == nil
            && layer.codebook == nil && layer.activationMode == .fp16 && layer.biases != nil
    }

    package static func combineRaw(
        hyperInput: MLXArray,
        sublayerOutput: MLXArray,
        rawInjection: MLXArray,
        hcCount: Int
    ) -> MLXArray {
        let scale = 1.0 / Float(hcCount)
        if let fused = Qwen4FusedGatedOpsKernel.gatedResidualUpdate(
            streams: hyperInput,
            injectionLogits: rawInjection,
            update: sublayerOutput,
            hcCount: hcCount,
            rawInjection: true
        ) {
            return fused
        }
        if let fused = Qwen4FusedOps.hcCombineGPU(
            hyperInput: hyperInput,
            sublayerOutput: sublayerOutput,
            injectionWeights: rawInjection,
            rawInjectionScale: scale
        ) {
            return fused
        }
        return combine(
            hyperInput: hyperInput,
            sublayerOutput: sublayerOutput,
            injectionWeights: 2.0 * sigmoid(rawInjection * scale)
        )
    }

    package static func combine(
        hyperInput: MLXArray,
        sublayerOutput: MLXArray,
        injectionWeights: MLXArray
    ) -> MLXArray {
        if injectionWeights.ndim >= 3,
           let fused = Qwen4FusedGatedOpsKernel.gatedResidualUpdate(
               streams: hyperInput,
               injectionLogits: injectionWeights,
               update: sublayerOutput,
               hcCount: injectionWeights.dim(2),
               rawInjection: false
           )
        {
            return fused
        }
        if let fused = Qwen4FusedOps.hcCombineGPU(
            hyperInput: hyperInput, sublayerOutput: sublayerOutput, injectionWeights: injectionWeights
        ) {
            return fused
        }
        let b = sublayerOutput.dim(0)
        let s = sublayerOutput.dim(1)
        let n = injectionWeights.dim(2)
        let h = sublayerOutput.dim(2)
        let injected = sublayerOutput.expandedDimensions(axis: -2) * injectionWeights.expandedDimensions(axis: -1)
        return hyperInput + injected.reshaped(b, s, n * h)
    }
}
