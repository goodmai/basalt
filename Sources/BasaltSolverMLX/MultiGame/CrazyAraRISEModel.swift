import BasaltSolver
import Foundation
import MLX
import MLXNN

public struct CrazyAraHeadDims: Sendable, Codable, Equatable {
    public let policyChannels: Int
    public let policyDim: Int
    public let valueChannels: Int
    public let valueHiddenDim: Int
    public let includeWDLHead: Bool
    public let includeMovesLeftHead: Bool

    public init(
        policyChannels: Int = 16,
        policyDim: Int = 2048,
        valueChannels: Int = 8,
        valueHiddenDim: Int = 64,
        includeWDLHead: Bool = true,
        includeMovesLeftHead: Bool = true
    ) {
        self.policyChannels = max(1, policyChannels)
        self.policyDim = max(1, policyDim)
        self.valueChannels = max(1, valueChannels)
        self.valueHiddenDim = max(4, valueHiddenDim)
        self.includeWDLHead = includeWDLHead
        self.includeMovesLeftHead = includeMovesLeftHead
    }
}

public struct CrazyAraRISEBlockSpec: Sendable, Codable, Equatable {
    public let stemChannels: Int
    public let numBlocks: Int
    public let expansionFactor: Int
    public let seDivisor: Int
    public let kernelSize: Int

    public init(
        stemChannels: Int = 64,
        numBlocks: Int = 3,
        expansionFactor: Int = 2,
        seDivisor: Int = 4,
        kernelSize: Int = 3
    ) {
        self.stemChannels = max(4, stemChannels)
        self.numBlocks = max(1, numBlocks)
        self.expansionFactor = max(1, expansionFactor)
        self.seDivisor = max(1, seDivisor)
        let safeKernel = max(1, kernelSize)
        self.kernelSize = safeKernel.isMultiple(of: 2) ? safeKernel + 1 : safeKernel
    }
}

public struct CrazyAraRISEv2Config: Sendable, Codable, Equatable {
    public let geometry: BoardGeometry
    public let inputChannels: Int
    public let trunk: CrazyAraRISEBlockSpec
    public let heads: CrazyAraHeadDims

    public var stemChannels: Int { trunk.stemChannels }
    public var numBlocks: Int { trunk.numBlocks }
    public var policyDim: Int { heads.policyDim }

    public init(
        geometry: BoardGeometry = .crazyhouse,
        inputChannels: Int = 52,
        trunk: CrazyAraRISEBlockSpec = CrazyAraRISEBlockSpec(),
        heads: CrazyAraHeadDims = CrazyAraHeadDims()
    ) {
        self.geometry = geometry
        self.inputChannels = max(1, inputChannels)
        self.trunk = trunk
        self.heads = heads
    }
}

public struct CrazyAraTransformerSpec: Sendable, Codable, Equatable {
    public let stemChannels: Int
    public let convBlocks: Int
    public let dModel: Int
    public let numHeads: Int
    public let numTransformerLayers: Int
    public let ffnDim: Int

    public init(
        stemChannels: Int = 64,
        convBlocks: Int = 2,
        dModel: Int = 64,
        numHeads: Int = 4,
        numTransformerLayers: Int = 2,
        ffnDim: Int = 128
    ) {
        let safeHeads = max(1, numHeads)
        self.stemChannels = max(4, stemChannels)
        self.convBlocks = max(0, convBlocks)
        self.dModel = max(safeHeads, (max(safeHeads, dModel) / safeHeads) * safeHeads)
        self.numHeads = safeHeads
        self.numTransformerLayers = max(1, numTransformerLayers)
        self.ffnDim = max(8, ffnDim)
    }
}

public struct CrazyAraAlphaVileConfig: Sendable, Codable, Equatable {
    public let geometry: BoardGeometry
    public let inputChannels: Int
    public let transformer: CrazyAraTransformerSpec
    public let policyTokenDim: Int
    public let policyDim: Int
    public let valueHiddenDim: Int

    public init(
        geometry: BoardGeometry = .chess,
        inputChannels: Int = 52,
        transformer: CrazyAraTransformerSpec = CrazyAraTransformerSpec(),
        policyTokenDim: Int = 8,
        policyDim: Int = 1858,
        valueHiddenDim: Int = 64
    ) {
        self.geometry = geometry
        self.inputChannels = max(1, inputChannels)
        self.transformer = transformer
        self.policyTokenDim = max(1, policyTokenDim)
        self.policyDim = max(1, policyDim)
        self.valueHiddenDim = max(4, valueHiddenDim)
    }
}

public struct CrazyAraOutput {
    public let policyLogits: MLXArray
    public let value: MLXArray
    public let wdl: MLXArray?
    public let movesLeft: MLXArray?

    public init(policyLogits: MLXArray, value: MLXArray, wdl: MLXArray? = nil, movesLeft: MLXArray? = nil) {
        self.policyLogits = policyLogits
        self.value = value
        self.wdl = wdl
        self.movesLeft = movesLeft
    }
}

final class SqueezeExcitation2D: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(channels: Int, divisor: Int) {
        let squeezed = max(1, channels / max(1, divisor))
        _fc1.wrappedValue = Linear(channels, squeezed)
        _fc2.wrappedValue = Linear(squeezed, channels)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let pooled = MLX.mean(x, axes: [1, 2], keepDims: true)
        return x * MLXNN.sigmoid(fc2(MLXNN.silu(fc1(pooled))))
    }
}

final class InvertedResidualSEBlock: Module {
    @ModuleInfo(key: "expand_conv") var expandConv: Conv2d
    @ModuleInfo(key: "expand_bn") var expandBN: BatchNorm
    @ModuleInfo(key: "dw_conv") var dwConv: Conv2d
    @ModuleInfo(key: "dw_bn") var dwBN: BatchNorm
    @ModuleInfo(key: "se") var se: SqueezeExcitation2D
    @ModuleInfo(key: "proj_conv") var projConv: Conv2d
    @ModuleInfo(key: "proj_bn") var projBN: BatchNorm

    init(channels: Int, expansion: Int, kernelSize: Int, seDivisor: Int) {
        let mid = max(channels, channels * max(1, expansion))
        let pad = kernelSize / 2
        _expandConv.wrappedValue = Conv2d(inputChannels: channels, outputChannels: mid, kernelSize: 1, bias: false)
        _expandBN.wrappedValue = BatchNorm(featureCount: mid)
        _dwConv.wrappedValue = Conv2d(
            inputChannels: mid, outputChannels: mid, kernelSize: IntOrPair(kernelSize),
            stride: 1, padding: IntOrPair(pad), groups: mid, bias: false
        )
        _dwBN.wrappedValue = BatchNorm(featureCount: mid)
        _se.wrappedValue = SqueezeExcitation2D(channels: mid, divisor: seDivisor)
        _projConv.wrappedValue = Conv2d(inputChannels: mid, outputChannels: channels, kernelSize: 1, bias: false)
        _projBN.wrappedValue = BatchNorm(featureCount: channels)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let expanded = MLXNN.silu(expandBN(expandConv(x)))
        let depthwise = se(MLXNN.silu(dwBN(dwConv(expanded))))
        return x + projBN(projConv(depthwise))
    }
}

public final class CrazyAraRISEv2Model: Module {
    public let config: CrazyAraRISEv2Config

    @ModuleInfo(key: "stem_conv") var stemConv: Conv2d
    @ModuleInfo(key: "stem_bn") var stemBN: BatchNorm
    @ModuleInfo(key: "blocks") var blocks: [InvertedResidualSEBlock]
    @ModuleInfo(key: "pol_conv") var polConv: Conv2d
    @ModuleInfo(key: "pol_bn") var polBN: BatchNorm
    @ModuleInfo(key: "pol_linear") var polLinear: Linear
    @ModuleInfo(key: "val_conv") var valConv: Conv2d
    @ModuleInfo(key: "val_bn") var valBN: BatchNorm
    @ModuleInfo(key: "val_fc1") var valFc1: Linear
    @ModuleInfo(key: "val_out") var valOut: Linear
    @ModuleInfo(key: "wdl_out") var wdlOut: Linear?
    @ModuleInfo(key: "moves_left_out") var movesLeftOut: Linear?

    public init(config: CrazyAraRISEv2Config) {
        self.config = config
        let c = config.trunk.stemChannels
        let h = config.heads
        _stemConv.wrappedValue = Conv2d(
            inputChannels: config.inputChannels, outputChannels: c, kernelSize: 3, padding: 1, bias: false
        )
        _stemBN.wrappedValue = BatchNorm(featureCount: c)
        _blocks.wrappedValue = (0 ..< config.trunk.numBlocks).map { _ in
            InvertedResidualSEBlock(
                channels: c, expansion: config.trunk.expansionFactor,
                kernelSize: config.trunk.kernelSize, seDivisor: config.trunk.seDivisor
            )
        }
        _polConv.wrappedValue = Conv2d(inputChannels: c, outputChannels: h.policyChannels, kernelSize: 1, bias: false)
        _polBN.wrappedValue = BatchNorm(featureCount: h.policyChannels)
        _polLinear.wrappedValue = Linear(config.geometry.squareCount * h.policyChannels, h.policyDim)
        _valConv.wrappedValue = Conv2d(inputChannels: c, outputChannels: h.valueChannels, kernelSize: 1, bias: false)
        _valBN.wrappedValue = BatchNorm(featureCount: h.valueChannels)
        _valFc1.wrappedValue = Linear(h.valueChannels, h.valueHiddenDim)
        _valOut.wrappedValue = Linear(h.valueHiddenDim, 1)
        _wdlOut.wrappedValue = h.includeWDLHead ? Linear(h.valueHiddenDim, 3) : nil
        _movesLeftOut.wrappedValue = h.includeMovesLeftHead ? Linear(h.valueHiddenDim, 1) : nil
        super.init()
        self.train(false)
    }

    public func callAsFunction(_ xNHWC: MLXArray) -> CrazyAraOutput {
        let b = xNHWC.dim(0)
        var h = MLXNN.silu(stemBN(stemConv(xNHWC.asType(.float32))))
        for block in blocks { h = block(h) }
        let policyLogits = polLinear(MLXNN.silu(polBN(polConv(h))).reshaped(b, -1))
        let valPool = MLX.mean(MLXNN.silu(valBN(valConv(h))), axes: [1, 2])
        let valHidden = MLXNN.silu(valFc1(valPool))
        let wdl = wdlOut.map { MLX.softmax($0(valHidden), axis: -1) }
        let movesLeft = movesLeftOut.map { MLXNN.softplus($0(valHidden)) }
        return CrazyAraOutput(policyLogits: policyLogits, value: MLX.tanh(valOut(valHidden)), wdl: wdl, movesLeft: movesLeft)
    }

    public func evaluate(boardPlanesNHWC: MLXArray) throws(MultiGameModelError) -> [MultiGameEvaluation] {
        guard config.trunk.kernelSize >= 1, !config.trunk.kernelSize.isMultiple(of: 2) else {
            throw .invalidSpecification("CrazyAraRISEv2 kernelSize (\(config.trunk.kernelSize)) must be positive and odd")
        }
        try MultiGameMLXHelpers.validateBoardNHWC(
            boardPlanesNHWC, geometry: config.geometry, channels: config.inputChannels
        )
        return MultiGameMLXHelpers.extractEvaluations(
            output: self(boardPlanesNHWC),
            batchSize: boardPlanesNHWC.dim(0),
            policyDim: config.heads.policyDim,
            ecosystem: .crazyAra
        )
    }
}

final class AlphaVileConvBlock: Module {
    @ModuleInfo(key: "conv1") var conv1: Conv2d
    @ModuleInfo(key: "bn1") var bn1: BatchNorm
    @ModuleInfo(key: "conv2") var conv2: Conv2d
    @ModuleInfo(key: "bn2") var bn2: BatchNorm

    init(channels: Int) {
        _conv1.wrappedValue = Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: 3, padding: 1, bias: false)
        _bn1.wrappedValue = BatchNorm(featureCount: channels)
        _conv2.wrappedValue = Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: 3, padding: 1, bias: false)
        _bn2.wrappedValue = BatchNorm(featureCount: channels)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXNN.silu(x + bn2(conv2(MLXNN.silu(bn1(conv1(x))))))
    }
}

final class AlphaVileAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    let heads: Int
    let headDim: Int
    let scale: Float

    init(dModel: Int, heads: Int) {
        self.heads = max(1, heads)
        self.headDim = max(1, dModel / self.heads)
        self.scale = 1.0 / Foundation.sqrt(Float(self.headDim))
        _qProj.wrappedValue = Linear(dModel, dModel)
        _kProj.wrappedValue = Linear(dModel, dModel)
        _vProj.wrappedValue = Linear(dModel, dModel)
        _oProj.wrappedValue = Linear(dModel, dModel)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let l = x.dim(1)
        let q = qProj(x).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(x).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)
        let att = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        return oProj(att.transposed(0, 2, 1, 3).reshaped(b, l, heads * headDim))
    }
}

final class AlphaVileTransformerBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "attn") var attn: AlphaVileAttention
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "ffn1") var ffn1: Linear
    @ModuleInfo(key: "ffn2") var ffn2: Linear

    init(dModel: Int, heads: Int, ffnDim: Int) {
        _norm1.wrappedValue = LayerNorm(dimensions: dModel, eps: 1e-5)
        _attn.wrappedValue = AlphaVileAttention(dModel: dModel, heads: heads)
        _norm2.wrappedValue = LayerNorm(dimensions: dModel, eps: 1e-5)
        _ffn1.wrappedValue = Linear(dModel, ffnDim)
        _ffn2.wrappedValue = Linear(ffnDim, dModel)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x + attn(norm1(x))
        return h + ffn2(MLXNN.gelu(ffn1(norm2(h))))
    }
}

public final class CrazyAraAlphaVileModel: Module {
    public let config: CrazyAraAlphaVileConfig

    @ModuleInfo(key: "stem_conv") var stemConv: Conv2d
    @ModuleInfo(key: "stem_bn") var stemBN: BatchNorm
    @ModuleInfo(key: "conv_stack") var convStack: [AlphaVileConvBlock]
    @ModuleInfo(key: "token_proj") var tokenProj: Linear
    @ParameterInfo(key: "pos_embed") var posEmbed: MLXArray
    @ModuleInfo(key: "transformer_layers") var transformerLayers: [AlphaVileTransformerBlock]
    @ModuleInfo(key: "final_norm") var finalNorm: LayerNorm
    @ModuleInfo(key: "pol_token_proj") var polTokenProj: Linear
    @ModuleInfo(key: "pol_linear") var polLinear: Linear
    @ModuleInfo(key: "val_fc1") var valFc1: Linear
    @ModuleInfo(key: "val_out") var valOut: Linear

    public init(config: CrazyAraAlphaVileConfig, seed: UInt64 = 1) {
        self.config = config
        let sqCount = config.geometry.squareCount
        let t = config.transformer
        _stemConv.wrappedValue = Conv2d(
            inputChannels: config.inputChannels, outputChannels: t.stemChannels, kernelSize: 3, padding: 1, bias: false
        )
        _stemBN.wrappedValue = BatchNorm(featureCount: t.stemChannels)
        _convStack.wrappedValue = (0 ..< t.convBlocks).map { _ in AlphaVileConvBlock(channels: t.stemChannels) }
        _tokenProj.wrappedValue = Linear(t.stemChannels, t.dModel)
        _posEmbed.wrappedValue = MLXRandom.normal(
            [1, sqCount, t.dModel], dtype: .float32, key: MLXRandom.key(seed)
        ) * MLXArray(Float(0.02))
        _transformerLayers.wrappedValue = (0 ..< t.numTransformerLayers).map { _ in
            AlphaVileTransformerBlock(dModel: t.dModel, heads: t.numHeads, ffnDim: t.ffnDim)
        }
        _finalNorm.wrappedValue = LayerNorm(dimensions: t.dModel, eps: 1e-5)
        _polTokenProj.wrappedValue = Linear(t.dModel, config.policyTokenDim)
        _polLinear.wrappedValue = Linear(sqCount * config.policyTokenDim, config.policyDim)
        _valFc1.wrappedValue = Linear(t.dModel, config.valueHiddenDim)
        _valOut.wrappedValue = Linear(config.valueHiddenDim, 1)
        super.init()
        self.train(false)
    }

    public func callAsFunction(_ xNHWC: MLXArray) -> CrazyAraOutput {
        let b = xNHWC.dim(0)
        let sqCount = config.geometry.squareCount
        var h = MLXNN.silu(stemBN(stemConv(xNHWC.asType(.float32))))
        for block in convStack { h = block(h) }
        var tokens = tokenProj(h.reshaped(b, sqCount, config.transformer.stemChannels)) + posEmbed
        for layer in transformerLayers { tokens = layer(tokens) }
        let normed = finalNorm(tokens)
        let policyLogits = polLinear(MLXNN.silu(polTokenProj(normed)).reshaped(b, -1))
        let value = MLX.tanh(valOut(MLXNN.silu(valFc1(MLX.mean(normed, axis: 1)))))
        return CrazyAraOutput(policyLogits: policyLogits, value: value)
    }

    public func evaluate(boardPlanesNHWC: MLXArray) throws(MultiGameModelError) -> [MultiGameEvaluation] {
        guard config.transformer.numHeads >= 1,
              config.transformer.dModel >= config.transformer.numHeads,
              config.transformer.dModel.isMultiple(of: config.transformer.numHeads) else {
            throw .invalidSpecification("dModel (\(config.transformer.dModel)) must be a positive multiple of numHeads (\(config.transformer.numHeads))")
        }
        try MultiGameMLXHelpers.validateBoardNHWC(
            boardPlanesNHWC, geometry: config.geometry, channels: config.inputChannels
        )
        return MultiGameMLXHelpers.extractEvaluations(
            output: self(boardPlanesNHWC),
            batchSize: boardPlanesNHWC.dim(0),
            policyDim: config.policyDim,
            ecosystem: .crazyAra
        )
    }
}

enum MultiGameMLXHelpers {
    static func validateBoardNHWC(
        _ x: MLXArray, geometry: BoardGeometry, channels: Int
    ) throws(MultiGameModelError) {
        guard x.ndim == 4, x.dim(0) >= 1,
              x.dim(1) == geometry.height, x.dim(2) == geometry.width, x.dim(3) == channels else {
            throw .invalidTensorShape(
                "Expected NHWC tensor [B, \(geometry.height), \(geometry.width), \(channels)], got \(x.shape)"
            )
        }
    }

    static func extractEvaluations(
        output: CrazyAraOutput, batchSize: Int, policyDim: Int, ecosystem: MultiGameEcosystem
    ) -> [MultiGameEvaluation] {
        var toEval = [output.policyLogits, output.value]
        if let wdl = output.wdl { toEval.append(wdl) }
        if let ml = output.movesLeft { toEval.append(ml) }
        MLX.eval(toEval)
        let polArr = output.policyLogits.asArray(Float.self)
        let valArr = output.value.asArray(Float.self)
        let wdlArr = output.wdl?.asArray(Float.self)
        let mlArr = output.movesLeft?.asArray(Float.self)
        return (0 ..< batchSize).map { i in
            let logits = Array(polArr[i * policyDim ..< (i + 1) * policyDim])
            let wdl = wdlArr.map { MultiGameWDL(win: $0[i * 3], draw: $0[i * 3 + 1], loss: $0[i * 3 + 2]) }
            return MultiGameEvaluation(
                policyLogits: logits, value: valArr[i], wdl: wdl, movesLeft: mlArr?[i], ecosystem: ecosystem
            )
        }
    }
}
