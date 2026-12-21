import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

private func validateConditionTensor(
    _ condition: MLXArray?,
    expectedChannels: Int,
    batchSize: Int,
    timeSteps: Int,
    context: String
) throws(BasaltError) {
    if expectedChannels == 0 {
        guard condition == nil else {
            throw .invalidRequestStructure(details: "\(context) received condition when conditionChannels is 0")
        }
        return
    }
    guard let condition, condition.ndim == 3, condition.dim(0) == batchSize,
          condition.dim(1) == timeSteps, condition.dim(2) == expectedChannels else {
        throw .invalidRequestStructure(details: "\(context) requires condition [\(batchSize), \(timeSteps), \(expectedChannels)]")
    }
}

public final class WaveNetResidualBlock: Module {
    public let dilation: Int
    public let kernelSize: Int
    public let residualChannels: Int
    public let dilationChannels: Int
    public let skipChannels: Int
    public let conditionChannels: Int
    public let isCausal: Bool

    @ModuleInfo(key: "dilated_conv") public var dilatedConv: Conv1d
    @ModuleInfo(key: "cond_proj") public var condProj: Conv1d?
    @ModuleInfo(key: "residual_proj") public var residualProj: Conv1d
    @ModuleInfo(key: "skip_proj") public var skipProj: Conv1d

    public init(config: WaveNetConfig, dilation: Int, isCausal: Bool = true) throws(BasaltError) {
        let valid = try config.validated()
        guard dilation >= 1 else {
            throw .invalidRequestStructure(details: "WaveNetResidualBlock dilation must be >= 1, got \(dilation)")
        }
        guard isCausal || (valid.kernelSize % 2 == 1) else {
            throw .invalidRequestStructure(details: "Non-causal WaveNetResidualBlock requires odd kernelSize, got \(valid.kernelSize)")
        }
        self.dilation = dilation
        self.kernelSize = valid.kernelSize
        self.residualChannels = valid.residualChannels
        self.dilationChannels = valid.dilationChannels
        self.skipChannels = valid.skipChannels
        self.conditionChannels = valid.conditionChannels
        self.isCausal = isCausal
        let convPad = isCausal ? 0 : ((valid.kernelSize - 1) * dilation) / 2
        _dilatedConv.wrappedValue = Conv1d(
            inputChannels: valid.residualChannels,
            outputChannels: 2 * valid.dilationChannels,
            kernelSize: valid.kernelSize,
            padding: convPad,
            dilation: dilation
        )
        _condProj.wrappedValue = valid.conditionChannels > 0
            ? Conv1d(inputChannels: valid.conditionChannels, outputChannels: 2 * valid.dilationChannels, kernelSize: 1)
            : nil
        _residualProj.wrappedValue = Conv1d(inputChannels: valid.dilationChannels, outputChannels: valid.residualChannels, kernelSize: 1)
        _skipProj.wrappedValue = Conv1d(inputChannels: valid.dilationChannels, outputChannels: valid.skipChannels, kernelSize: 1)
        super.init()
    }

    public convenience init(
        channels: Int,
        kernelSize: Int = 3,
        dilation: Int = 1,
        conditionChannels: Int = 0,
        isCausal: Bool = true
    ) throws(BasaltError) {
        let cfg = WaveNetConfig {
            $0.quantizationChannels = 2
            $0.residualChannels = channels
            $0.dilationChannels = channels
            $0.skipChannels = channels
            $0.kernelSize = kernelSize
            $0.layersPerCycle = 1
            $0.numCycles = 1
            $0.conditionChannels = conditionChannels
        }
        try self.init(config: cfg, dilation: dilation, isCausal: isCausal)
    }

    public func callAsFunction(_ x: MLXArray, condition: MLXArray? = nil) -> (residual: MLXArray, skip: MLXArray) {
        let x32 = x.dtype == .float32 ? x : x.asType(.float32)
        let leftPad = isCausal ? (kernelSize - 1) * dilation : 0
        let convInput = leftPad > 0 ? MLX.padded(x32, widths: [IntOrPair(0), IntOrPair((leftPad, 0)), IntOrPair(0)]) : x32
        var preAct = dilatedConv(convInput).asType(.float32)
        if let condProj, let condition {
            preAct = preAct + condProj(condition.dtype == .float32 ? condition : condition.asType(.float32)).asType(.float32)
        }
        let gated = MLX.tanh(preAct[0..., 0..., ..<dilationChannels]) * MLX.sigmoid(preAct[0..., 0..., dilationChannels...])
        return (residual: x32 + residualProj(gated).asType(.float32), skip: skipProj(gated).asType(.float32))
    }
}

public final class WaveNetModel: Module {
    public let config: WaveNetConfig

    @ModuleInfo(key: "input_embedding") public var inputEmbedding: Embedding
    @ModuleInfo(key: "input_conv") public var inputConv: Conv1d
    @ModuleInfo(key: "blocks") public var blocks: [WaveNetResidualBlock]
    @ModuleInfo(key: "post_conv1") public var postConv1: Conv1d
    @ModuleInfo(key: "post_conv2") public var postConv2: Conv1d

    public init(config: WaveNetConfig) throws(BasaltError) {
        let valid = try config.validated()
        self.config = valid
        _inputEmbedding.wrappedValue = Embedding(embeddingCount: valid.quantizationChannels, dimensions: valid.residualChannels)
        _inputConv.wrappedValue = Conv1d(inputChannels: valid.residualChannels, outputChannels: valid.residualChannels, kernelSize: 1)
        var builtBlocks: [WaveNetResidualBlock] = []
        builtBlocks.reserveCapacity(valid.totalLayers)
        for _ in 0 ..< valid.numCycles {
            for layer in 0 ..< valid.layersPerCycle {
                builtBlocks.append(try WaveNetResidualBlock(config: valid, dilation: 1 << layer))
            }
        }
        _blocks.wrappedValue = builtBlocks
        _postConv1.wrappedValue = Conv1d(inputChannels: valid.skipChannels, outputChannels: valid.skipChannels, kernelSize: 1)
        _postConv2.wrappedValue = Conv1d(inputChannels: valid.skipChannels, outputChannels: valid.quantizationChannels, kernelSize: 1)
        super.init()
    }
}

extension WaveNetModel {
    public func callAsFunction(_ tokens: MLXArray, condition: MLXArray? = nil) throws(BasaltError) -> MLXArray {
        try validateInputs(tokens: tokens, condition: condition, minLength: 1, context: "WaveNetModel.callAsFunction")
        return forwardUnchecked(tokens, condition: condition)
    }

    public func teacherForcedLoss(tokens: MLXArray, condition: MLXArray? = nil) throws(BasaltError) -> MLXArray {
        try validateInputs(tokens: tokens, condition: condition, minLength: 2, context: "WaveNetModel.teacherForcedLoss")
        return teacherForcedLossUnchecked(tokens: tokens, condition: condition)
    }

    public func synthesize(
        seed: MLXArray,
        steps: Int,
        condition: MLXArray? = nil,
        temperature: Float = 0.0,
        key: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        guard seed.ndim == 2, seed.dim(0) > 0, seed.dim(1) > 0, steps >= 1, temperature.isFinite, temperature >= 0 else {
            throw .invalidRequestStructure(details: "WaveNetModel.synthesize invalid seed \(seed.shape), steps \(steps), or temperature \(temperature)")
        }
        try validateConditionTensor(condition, expectedChannels: config.conditionChannels, batchSize: seed.dim(0), timeSteps: seed.dim(1) + steps, context: "WaveNetModel.synthesize")
        let rf = config.receptiveField
        var generated = seed.dtype == .int32 ? seed : seed.asType(.int32)
        var activeKey = key
        for _ in 0 ..< steps {
            let curLen = generated.dim(1)
            let startIdx = max(0, curLen - rf)
            let condWindow = condition.map { $0[0..., startIdx ..< curLen, 0...] }
            let lastLogits = forwardUnchecked(generated[0..., startIdx...], condition: condWindow)[0..., -1, 0...]
            let nextToken = sampleNextToken(logits: lastLogits, temperature: temperature, activeKey: &activeKey)
            generated = concatenated([generated, nextToken], axis: 1)
        }
        return generated
    }

    private func sampleNextToken(logits: MLXArray, temperature: Float, activeKey: inout MLXArray?) -> MLXArray {
        if temperature <= 0.0 {
            return argMax(logits, axis: -1).asType(.int32).expandedDimensions(axis: 1)
        }
        var stepKey: MLXArray?
        if let key = activeKey {
            let splitKeys = MLXRandom.split(key: key)
            activeKey = splitKeys.0
            stepKey = splitKeys.1
        }
        return MLXRandom.categorical(logits / temperature, axis: -1, key: stepKey).asType(.int32).expandedDimensions(axis: 1)
    }

    internal func forwardUnchecked(_ tokens: MLXArray, condition: MLXArray? = nil) -> MLXArray {
        let tokenIds = tokens.dtype == .int32 ? tokens : tokens.asType(.int32)
        var h = inputConv(inputEmbedding(tokenIds).asType(.float32)).asType(.float32)
        var skipSum = MLXArray.zeros([h.dim(0), h.dim(1), config.skipChannels], dtype: .float32)
        for block in blocks {
            let (nextH, skip) = block(h, condition: condition)
            h = nextH
            skipSum = skipSum + skip
        }
        return postConv2(MLXNN.relu(postConv1(MLXNN.relu(skipSum)).asType(.float32))).asType(.float32)
    }

    internal func teacherForcedLossUnchecked(tokens: MLXArray, condition: MLXArray? = nil) -> MLXArray {
        let length = tokens.dim(1)
        let inputs = tokens[0..., ..<(length - 1)]
        let targets = tokens[0..., 1...].asType(.int32)
        let condSlice = condition.map { $0[0..., ..<(length - 1), 0...] }
        return MLXNN.crossEntropy(logits: forwardUnchecked(inputs, condition: condSlice), targets: targets, reduction: .mean)
    }

    internal func validateInputs(tokens: MLXArray, condition: MLXArray?, minLength: Int, context: String) throws(BasaltError) {
        guard tokens.ndim == 2, tokens.dim(0) > 0, tokens.dim(1) >= minLength else {
            throw .invalidRequestStructure(details: "\(context) expects [B, T] with T >= \(minLength), got \(tokens.shape)")
        }
        try validateConditionTensor(condition, expectedChannels: config.conditionChannels, batchSize: tokens.dim(0), timeSteps: tokens.dim(1), context: context)
    }
}

public final class AffineCouplingLayer: Module {
    public let channels: Int
    public let halfChannels: Int
    public let conditionChannels: Int
    public let logScaleClamp: Float

    @ModuleInfo(key: "in_proj") public var inProj: Conv1d
    @ModuleInfo(key: "wn_blocks") public var wnBlocks: [WaveNetResidualBlock]
    @ModuleInfo(key: "out_proj") public var outProj: Conv1d

    public init(config: WaveGlowFlowConfig) throws(BasaltError) {
        let valid = try config.validated()
        self.channels = valid.groupSize
        self.halfChannels = valid.groupSize / 2
        self.conditionChannels = valid.conditionChannels
        self.logScaleClamp = valid.logScaleClamp
        _inProj.wrappedValue = Conv1d(inputChannels: valid.groupSize / 2, outputChannels: valid.wnChannels, kernelSize: 1)
        var builtBlocks: [WaveNetResidualBlock] = []
        builtBlocks.reserveCapacity(valid.wnLayers)
        for layer in 0 ..< valid.wnLayers {
            builtBlocks.append(try WaveNetResidualBlock(channels: valid.wnChannels, kernelSize: 3, dilation: 1 << layer, conditionChannels: valid.conditionChannels, isCausal: false))
        }
        _wnBlocks.wrappedValue = builtBlocks
        _outProj.wrappedValue = Conv1d(inputChannels: valid.wnChannels, outputChannels: valid.groupSize, kernelSize: 1)
        super.init()
    }

    public func forward(_ x: MLXArray, condition: MLXArray? = nil) throws(BasaltError) -> (output: MLXArray, logDet: MLXArray) {
        try validateTensor(x, condition: condition, context: "AffineCouplingLayer.forward")
        return forwardUnchecked(x, condition: condition)
    }

    public func inverse(_ y: MLXArray, condition: MLXArray? = nil) throws(BasaltError) -> MLXArray {
        try validateTensor(y, condition: condition, context: "AffineCouplingLayer.inverse")
        return inverseUnchecked(y, condition: condition)
    }

    internal func forwardUnchecked(_ x: MLXArray, condition: MLXArray? = nil) -> (output: MLXArray, logDet: MLXArray) {
        let x32 = x.dtype == .float32 ? x : x.asType(.float32)
        let xA = x32[0..., 0..., ..<halfChannels]
        let xB = x32[0..., 0..., halfChannels...]
        let (logScale, shift) = couplingParameters(xA, condition: condition)
        return (output: concatenated([xA, xB * MLX.exp(logScale) + shift], axis: -1), logDet: MLX.sum(logScale, axes: [1, 2]))
    }

    internal func inverseUnchecked(_ y: MLXArray, condition: MLXArray? = nil) -> MLXArray {
        let y32 = y.dtype == .float32 ? y : y.asType(.float32)
        let yA = y32[0..., 0..., ..<halfChannels]
        let yB = y32[0..., 0..., halfChannels...]
        let (logScale, shift) = couplingParameters(yA, condition: condition)
        return concatenated([yA, (yB - shift) * MLX.exp(-logScale)], axis: -1)
    }

    private func couplingParameters(_ xA: MLXArray, condition: MLXArray?) -> (logScale: MLXArray, shift: MLXArray) {
        var h = inProj(xA).asType(.float32)
        var skipSum = MLXArray.zeros(h.shape, dtype: .float32)
        for block in wnBlocks {
            let (nextH, skip) = block(h, condition: condition)
            h = nextH
            skipSum = skipSum + skip
        }
        let params = outProj(skipSum).asType(.float32)
        return (
            logScale: logScaleClamp * MLX.tanh(params[0..., 0..., ..<halfChannels]),
            shift: params[0..., 0..., halfChannels...]
        )
    }

    private func validateTensor(_ tensor: MLXArray, condition: MLXArray?, context: String) throws(BasaltError) {
        guard tensor.ndim == 3, tensor.dim(0) > 0, tensor.dim(1) > 0, tensor.dim(2) == channels else {
            throw .invalidRequestStructure(details: "\(context) expects [B, T, \(channels)], got \(tensor.shape)")
        }
        try validateConditionTensor(condition, expectedChannels: conditionChannels, batchSize: tensor.dim(0), timeSteps: tensor.dim(1), context: context)
    }
}

private struct OrthogonalLUFactors {
    let permData: [Float]
    let signData: [Float]
    let lowerMaskData: [Float]
    let upperMaskData: [Float]
    let eyeMaskData: [Float]
    let lowerInit: [Float]
    let upperInit: [Float]
    let logSInit: [Float]
}

public final class Invertible1x1ConvFlow: Module {
    public let channels: Int
    public let maxLogScale: Float

    @ParameterInfo(key: "lower_raw") public var lowerRaw: MLXArray
    @ParameterInfo(key: "upper_raw") public var upperRaw: MLXArray
    @ParameterInfo(key: "log_scale") public var logScale: MLXArray

    private let factors: OrthogonalLUFactors

    public init(channels: Int, maxLogScale: Float = 6.0) throws(BasaltError) {
        guard channels >= 2, maxLogScale.isFinite, maxLogScale > 0 else {
            throw .invalidRequestStructure(details: "Invertible1x1ConvFlow invalid channels=\(channels) or maxLogScale=\(maxLogScale)")
        }
        self.channels = channels
        self.maxLogScale = maxLogScale
        let decomposed = Self.decomposeOrthogonalLU(channels: channels, maxLogScale: maxLogScale)
        self.factors = decomposed
        _lowerRaw.wrappedValue = MLXArray(decomposed.lowerInit, [channels, channels])
        _upperRaw.wrappedValue = MLXArray(decomposed.upperInit, [channels, channels])
        _logScale.wrappedValue = MLXArray(decomposed.logSInit, [channels])
        super.init()
    }

    public func effectiveWeight() -> MLXArray {
        let shape = [channels, channels]
        let eyeMask = MLXArray(factors.eyeMaskData, shape)
        let safeLogS = MLX.clip(logScale.asType(.float32), min: -maxLogScale, max: maxLogScale)
        let lMat = lowerRaw.asType(.float32) * MLXArray(factors.lowerMaskData, shape) + eyeMask
        let diagU = (MLXArray(factors.signData, [channels]) * MLX.exp(safeLogS)).expandedDimensions(axis: 0) * eyeMask
        let uMat = upperRaw.asType(.float32) * MLXArray(factors.upperMaskData, shape) + diagU
        return matmul(MLXArray(factors.permData, shape), matmul(lMat, uMat))
    }

    public func logDetPerStep() -> MLXArray {
        MLX.sum(MLX.clip(logScale.asType(.float32), min: -maxLogScale, max: maxLogScale))
    }

    public func forward(_ x: MLXArray) throws(BasaltError) -> (output: MLXArray, logDet: MLXArray) {
        try validateTensor(x, context: "Invertible1x1ConvFlow.forward")
        return forwardUnchecked(x)
    }

    public func inverse(_ y: MLXArray) throws(BasaltError) -> MLXArray {
        try validateTensor(y, context: "Invertible1x1ConvFlow.inverse")
        return inverseUnchecked(y)
    }

    internal func forwardUnchecked(_ x: MLXArray) -> (output: MLXArray, logDet: MLXArray) {
        let x32 = x.dtype == .float32 ? x : x.asType(.float32)
        return (
            output: matmul(x32, effectiveWeight()),
            logDet: broadcast(logDetPerStep() * Float(x32.dim(1)), to: [x32.dim(0)])
        )
    }

    internal func inverseUnchecked(_ y: MLXArray) -> MLXArray {
        let y32 = y.dtype == .float32 ? y : y.asType(.float32)
        return matmul(y32, MLXLinalg.inv(effectiveWeight(), stream: .cpu))
    }

    private func validateTensor(_ tensor: MLXArray, context: String) throws(BasaltError) {
        guard tensor.ndim == 3, tensor.dim(0) > 0, tensor.dim(1) > 0, tensor.dim(2) == channels else {
            throw .invalidRequestStructure(details: "\(context) expects [B, T, \(channels)], got \(tensor.shape)")
        }
    }

    private static func decomposeOrthogonalLU(channels: Int, maxLogScale: Float) -> OrthogonalLUFactors {
        let (qMat, _) = MLXLinalg.qr(MLXRandom.normal([channels, channels], dtype: .float32), stream: .cpu)
        let (pivots, lMat, uMat) = MLXLinalg.lu(qMat, stream: .cpu)
        eval(pivots, lMat, uMat)
        let pivotIdx = pivots.asType(.int32).asArray(Int32.self)
        let lFlat = lMat.asType(.float32).asArray(Float.self)
        let uFlat = uMat.asType(.float32).asArray(Float.self)
        let zeros = Array(repeating: Float(0.0), count: channels * channels)
        var permData = zeros, lowerMask = zeros, upperMask = zeros, eyeMask = zeros, lowerInit = zeros, upperInit = zeros
        var signs = Array(repeating: Float(1.0), count: channels)
        var logSInit = Array(repeating: Float(0.0), count: channels)
        for row in 0 ..< channels {
            permData[row * channels + Int(pivotIdx[row])] = 1.0
            eyeMask[row * channels + row] = 1.0
            let diagVal = uFlat[row * channels + row]
            signs[row] = diagVal < 0.0 ? -1.0 : 1.0
            let rawLogS = Float(Foundation.log(max(Double(abs(diagVal)), 1e-6)))
            logSInit[row] = max(-maxLogScale, min(maxLogScale, rawLogS))
            for col in 0 ..< channels where row != col {
                let offset = row * channels + col
                if row > col {
                    lowerMask[offset] = 1.0
                    lowerInit[offset] = lFlat[offset]
                } else {
                    upperMask[offset] = 1.0
                    upperInit[offset] = uFlat[offset]
                }
            }
        }
        return OrthogonalLUFactors(permData: permData, signData: signs, lowerMaskData: lowerMask, upperMaskData: upperMask, eyeMaskData: eyeMask, lowerInit: lowerInit, upperInit: upperInit, logSInit: logSInit)
    }
}

public final class WaveGlowWaveformFlow: Module {
    public let config: WaveGlowFlowConfig

    @ModuleInfo(key: "inv_convs") public var invConvs: [Invertible1x1ConvFlow]
    @ModuleInfo(key: "couplings") public var couplings: [AffineCouplingLayer]

    public init(config: WaveGlowFlowConfig) throws(BasaltError) {
        let valid = try config.validated()
        self.config = valid
        let convMaxLogScale = max(valid.logScaleClamp, 6.0)
        var builtConvs: [Invertible1x1ConvFlow] = []
        var builtCouplings: [AffineCouplingLayer] = []
        builtConvs.reserveCapacity(valid.numFlows)
        builtCouplings.reserveCapacity(valid.numFlows)
        for _ in 0 ..< valid.numFlows {
            builtConvs.append(try Invertible1x1ConvFlow(channels: valid.groupSize, maxLogScale: convMaxLogScale))
            builtCouplings.append(try AffineCouplingLayer(config: valid))
        }
        _invConvs.wrappedValue = builtConvs
        _couplings.wrappedValue = builtCouplings
        super.init()
    }
}

extension WaveGlowWaveformFlow {
    public func squeeze(_ audio: MLXArray) throws(BasaltError) -> MLXArray {
        guard audio.ndim == 2, audio.dim(0) > 0, audio.dim(1) > 0, audio.dim(1).isMultiple(of: config.groupSize) else {
            throw .invalidRequestStructure(details: "WaveGlowWaveformFlow.squeeze expects [B, T] with T divisible by \(config.groupSize), got \(audio.shape)")
        }
        let a32 = audio.dtype == .float32 ? audio : audio.asType(.float32)
        return a32.reshaped([a32.dim(0), a32.dim(1) / config.groupSize, config.groupSize])
    }

    public func unsqueeze(_ squeezed: MLXArray) throws(BasaltError) -> MLXArray {
        guard squeezed.ndim == 3, squeezed.dim(0) > 0, squeezed.dim(1) > 0, squeezed.dim(2) == config.groupSize else {
            throw .invalidRequestStructure(details: "WaveGlowWaveformFlow.unsqueeze expects [B, T_g, \(config.groupSize)], got \(squeezed.shape)")
        }
        let s32 = squeezed.dtype == .float32 ? squeezed : squeezed.asType(.float32)
        return s32.reshaped([s32.dim(0), s32.dim(1) * config.groupSize])
    }

    public func forward(_ audio: MLXArray, condition: MLXArray? = nil) throws(BasaltError) -> (z: MLXArray, logDet: MLXArray) {
        let squeezed = try squeeze(audio)
        try validateConditionTensor(condition, expectedChannels: config.conditionChannels, batchSize: squeezed.dim(0), timeSteps: squeezed.dim(1), context: "WaveGlowWaveformFlow.forward")
        return forwardSqueezedUnchecked(squeezed, condition: condition)
    }

    public func inverse(_ z: MLXArray, condition: MLXArray? = nil) throws(BasaltError) -> MLXArray {
        guard z.ndim == 3, z.dim(0) > 0, z.dim(1) > 0, z.dim(2) == config.groupSize else {
            throw .invalidRequestStructure(details: "WaveGlowWaveformFlow.inverse expects [B, T_g, \(config.groupSize)], got \(z.shape)")
        }
        try validateConditionTensor(condition, expectedChannels: config.conditionChannels, batchSize: z.dim(0), timeSteps: z.dim(1), context: "WaveGlowWaveformFlow.inverse")
        var h = z.dtype == .float32 ? z : z.asType(.float32)
        for idx in stride(from: config.numFlows - 1, through: 0, by: -1) {
            h = invConvs[idx].inverseUnchecked(couplings[idx].inverseUnchecked(h, condition: condition))
        }
        return try unsqueeze(h)
    }

    public func nllLoss(audio: MLXArray, condition: MLXArray? = nil, sigma: Float = 1.0) throws(BasaltError) -> MLXArray {
        guard sigma.isFinite, sigma > 0 else {
            throw .invalidRequestStructure(details: "WaveGlowWaveformFlow.nllLoss sigma must be finite and positive, got \(sigma)")
        }
        let squeezed = try squeeze(audio)
        try validateConditionTensor(condition, expectedChannels: config.conditionChannels, batchSize: squeezed.dim(0), timeSteps: squeezed.dim(1), context: "WaveGlowWaveformFlow.nllLoss")
        return nllLossSqueezedUnchecked(squeezed: squeezed, condition: condition, sigma: sigma).nll
    }

    public func sample(
        batchSize: Int,
        length: Int,
        condition: MLXArray? = nil,
        sigma: Float = 1.0,
        key: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        guard batchSize > 0, length > 0, length.isMultiple(of: config.groupSize), sigma.isFinite, sigma > 0 else {
            throw .invalidRequestStructure(details: "WaveGlowWaveformFlow.sample invalid batchSize, length, or sigma")
        }
        let z = MLXRandom.normal([batchSize, length / config.groupSize, config.groupSize], dtype: .float32, key: key) * sigma
        return try inverse(z, condition: condition)
    }

    internal func forwardSqueezedUnchecked(_ squeezed: MLXArray, condition: MLXArray?) -> (z: MLXArray, logDet: MLXArray) {
        var h = squeezed
        var totalLogDet = MLXArray.zeros([h.dim(0)], dtype: .float32)
        for idx in 0 ..< config.numFlows {
            let (mixed, convLogDet) = invConvs[idx].forwardUnchecked(h)
            let (coupled, coupLogDet) = couplings[idx].forwardUnchecked(mixed, condition: condition)
            h = coupled
            totalLogDet = totalLogDet + convLogDet + coupLogDet
        }
        return (z: h, logDet: totalLogDet)
    }

    internal func nllLossSqueezedUnchecked(
        squeezed: MLXArray,
        condition: MLXArray?,
        sigma: Float
    ) -> (nll: MLXArray, meanLogDet: MLXArray) {
        let (z, logDet) = forwardSqueezedUnchecked(squeezed, condition: condition)
        let elementsPerSample = Float(z.dim(1) * z.dim(2))
        let invTwoSigmaSq = Float(0.5) / (sigma * sigma)
        let logConst = Float(0.5 * Foundation.log(2.0 * Double.pi * Double(sigma) * Double(sigma)))
        let nllPerSample = (MLX.sum(z * z, axes: [1, 2]) * invTwoSigmaSq - logDet) / elementsPerSample + logConst
        return (nll: MLX.mean(nllPerSample), meanLogDet: MLX.mean(logDet))
    }
}

public enum WaveNetFlowTrainer: Sendable {
    public static func trainWaveNetStep(
        model: WaveNetModel,
        tokens: MLXArray,
        condition: MLXArray? = nil,
        optimizer: some Optimizer
    ) throws(BasaltError) -> WaveNetTrainingReport {
        try model.validateInputs(tokens: tokens, condition: condition, minLength: 2, context: "WaveNetFlowTrainer.trainWaveNetStep")
        let inputs = condition.map { [tokens, $0] } ?? [tokens]
        let gradFn = valueAndGrad(model: model) { (net: WaveNetModel, arrays: [MLXArray]) -> [MLXArray] in
            [net.teacherForcedLossUnchecked(tokens: arrays[0], condition: arrays.count > 1 ? arrays[1] : nil)]
        }
        let (values, grads) = gradFn(model, inputs)
        eval(values, grads)
        let lossValue = values[0].item(Float.self)
        guard lossValue.isFinite, allGradientsFinite(grads) else {
            throw .inferenceError("WaveNetFlowTrainer.trainWaveNetStep produced non-finite loss or gradients")
        }
        optimizer.update(model: model, gradients: grads)
        eval(model, optimizer)
        return WaveNetTrainingReport(loss: lossValue)
    }

    public static func trainFlowStep(
        model: WaveGlowWaveformFlow,
        audio: MLXArray,
        condition: MLXArray? = nil,
        sigma: Float = 1.0,
        optimizer: some Optimizer
    ) throws(BasaltError) -> WaveFlowTrainingReport {
        guard sigma.isFinite, sigma > 0 else {
            throw .invalidRequestStructure(details: "WaveNetFlowTrainer.trainFlowStep sigma must be finite and positive, got \(sigma)")
        }
        let squeezed = try model.squeeze(audio)
        try validateConditionTensor(condition, expectedChannels: model.config.conditionChannels, batchSize: squeezed.dim(0), timeSteps: squeezed.dim(1), context: "WaveNetFlowTrainer.trainFlowStep")
        let inputs = condition.map { [squeezed, $0] } ?? [squeezed]
        let gradFn = valueAndGrad(model: model) { (flow: WaveGlowWaveformFlow, arrays: [MLXArray]) -> [MLXArray] in
            let result = flow.nllLossSqueezedUnchecked(squeezed: arrays[0], condition: arrays.count > 1 ? arrays[1] : nil, sigma: sigma)
            return [result.nll, stopGradient(result.meanLogDet)]
        }
        let (values, grads) = gradFn(model, inputs)
        eval(values, grads)
        let nllValue = values[0].item(Float.self)
        let meanLogDetValue = values[1].item(Float.self)
        guard nllValue.isFinite, meanLogDetValue.isFinite, allGradientsFinite(grads) else {
            throw .inferenceError("WaveNetFlowTrainer.trainFlowStep produced non-finite NLL or gradients")
        }
        optimizer.update(model: model, gradients: grads)
        eval(model, optimizer)
        return WaveFlowTrainingReport(nll: nllValue, meanLogDet: meanLogDetValue)
    }

    private static func allGradientsFinite(_ grads: ModuleParameters) -> Bool {
        for grad in grads.flattenedValues() {
            if !MLX.isFinite(grad).all().item(Bool.self) {
                return false
            }
        }
        return true
    }
}
