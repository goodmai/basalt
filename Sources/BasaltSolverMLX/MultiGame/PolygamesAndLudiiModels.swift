import BasaltSolver
import Foundation
import MLX
import MLXNN

public struct MultiGameConvHeadDims: Sendable, Codable, Equatable {
    public let policyChannels: Int
    public let policyDim: Int
    public let valueChannels: Int
    public let valueHiddenDim: Int

    public init(
        policyChannels: Int = 8,
        policyDim: Int = 81,
        valueChannels: Int = 8,
        valueHiddenDim: Int = 64
    ) {
        self.policyChannels = max(1, policyChannels)
        self.policyDim = max(1, policyDim)
        self.valueChannels = max(1, valueChannels)
        self.valueHiddenDim = max(4, valueHiddenDim)
    }
}

public struct PolygamesResNetConfig: Sendable, Codable, Equatable {
    public let geometry: BoardGeometry
    public let inputChannels: Int
    public let channels: Int
    public let numBlocks: Int
    public let kernelSize: Int
    public let heads: MultiGameConvHeadDims

    public var policyDim: Int { heads.policyDim }

    public init(
        geometry: BoardGeometry = .hex(size: 9),
        inputChannels: Int = 16,
        channels: Int = 64,
        numBlocks: Int = 3,
        kernelSize: Int = 3,
        heads: MultiGameConvHeadDims = MultiGameConvHeadDims()
    ) {
        self.geometry = geometry
        self.inputChannels = max(1, inputChannels)
        self.channels = max(4, channels)
        self.numBlocks = max(1, numBlocks)
        let safeKernel = max(1, kernelSize)
        self.kernelSize = safeKernel.isMultiple(of: 2) ? safeKernel + 1 : safeKernel
        self.heads = heads
    }
}

public struct PolygamesPUCTOutput {
    public let policyLogits: MLXArray
    public let value: MLXArray

    public init(policyLogits: MLXArray, value: MLXArray) {
        self.policyLogits = policyLogits
        self.value = value
    }
}

final class PolygamesResidualBlock: Module {
    @ModuleInfo(key: "conv1") var conv1: Conv2d
    @ModuleInfo(key: "bn1") var bn1: BatchNorm
    @ModuleInfo(key: "conv2") var conv2: Conv2d
    @ModuleInfo(key: "bn2") var bn2: BatchNorm

    init(channels: Int, kernelSize: Int) {
        let pad = kernelSize / 2
        _conv1.wrappedValue = Conv2d(
            inputChannels: channels, outputChannels: channels,
            kernelSize: IntOrPair(kernelSize), padding: IntOrPair(pad), bias: false
        )
        _bn1.wrappedValue = BatchNorm(featureCount: channels)
        _conv2.wrappedValue = Conv2d(
            inputChannels: channels, outputChannels: channels,
            kernelSize: IntOrPair(kernelSize), padding: IntOrPair(pad), bias: false
        )
        _bn2.wrappedValue = BatchNorm(featureCount: channels)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXNN.relu(x + bn2(conv2(MLXNN.relu(bn1(conv1(x))))))
    }
}

public final class PolygamesResNetModel: Module {
    public let config: PolygamesResNetConfig

    @ModuleInfo(key: "stem_conv") var stemConv: Conv2d
    @ModuleInfo(key: "stem_bn") var stemBN: BatchNorm
    @ModuleInfo(key: "blocks") var blocks: [PolygamesResidualBlock]
    @ModuleInfo(key: "pol_conv") var polConv: Conv2d
    @ModuleInfo(key: "pol_bn") var polBN: BatchNorm
    @ModuleInfo(key: "pol_linear") var polLinear: Linear
    @ModuleInfo(key: "val_conv") var valConv: Conv2d
    @ModuleInfo(key: "val_bn") var valBN: BatchNorm
    @ModuleInfo(key: "val_fc1") var valFc1: Linear
    @ModuleInfo(key: "val_out") var valOut: Linear

    public init(config: PolygamesResNetConfig) {
        self.config = config
        let c = config.channels
        let pad = config.kernelSize / 2
        let h = config.heads
        _stemConv.wrappedValue = Conv2d(
            inputChannels: config.inputChannels, outputChannels: c,
            kernelSize: IntOrPair(config.kernelSize), padding: IntOrPair(pad), bias: false
        )
        _stemBN.wrappedValue = BatchNorm(featureCount: c)
        _blocks.wrappedValue = (0 ..< config.numBlocks).map { _ in
            PolygamesResidualBlock(channels: c, kernelSize: config.kernelSize)
        }
        _polConv.wrappedValue = Conv2d(inputChannels: c, outputChannels: h.policyChannels, kernelSize: 1, bias: false)
        _polBN.wrappedValue = BatchNorm(featureCount: h.policyChannels)
        _polLinear.wrappedValue = Linear(config.geometry.squareCount * h.policyChannels, h.policyDim)
        _valConv.wrappedValue = Conv2d(inputChannels: c, outputChannels: h.valueChannels, kernelSize: 1, bias: false)
        _valBN.wrappedValue = BatchNorm(featureCount: h.valueChannels)
        _valFc1.wrappedValue = Linear(h.valueChannels * 2, h.valueHiddenDim)
        _valOut.wrappedValue = Linear(h.valueHiddenDim, 1)
        super.init()
        self.train(false)
    }

    public func callAsFunction(_ xNHWC: MLXArray) -> PolygamesPUCTOutput {
        let b = xNHWC.dim(0)
        var h = MLXNN.relu(stemBN(stemConv(xNHWC.asType(.float32))))
        for block in blocks { h = block(h) }
        let policyLogits = polLinear(MLXNN.relu(polBN(polConv(h))).reshaped(b, -1))
        let valMap = MLXNN.relu(valBN(valConv(h)))
        let valPooled = MLX.concatenated([MLX.mean(valMap, axes: [1, 2]), MLX.max(valMap, axes: [1, 2])], axis: -1)
        let value = MLX.tanh(valOut(MLXNN.relu(valFc1(valPooled))))
        return PolygamesPUCTOutput(policyLogits: policyLogits, value: value)
    }

    public func evaluate(boardPlanesNHWC: MLXArray) throws(MultiGameModelError) -> [MultiGameEvaluation] {
        try MultiGameMLXHelpers.validateBoardNHWC(
            boardPlanesNHWC, geometry: config.geometry, channels: config.inputChannels
        )
        let out = self(boardPlanesNHWC)
        return MultiGameMLXHelpers.extractEvaluations(
            output: CrazyAraOutput(policyLogits: out.policyLogits, value: out.value),
            batchSize: boardPlanesNHWC.dim(0),
            policyDim: config.heads.policyDim,
            ecosystem: .polygames
        )
    }
}

public struct LudiiPatternSpec: Sendable, Codable, Equatable {
    public let tupleVocabSize: Int
    public let patternEmbeddingDim: Int
    public let convChannels: Int
    public let convLayers: Int

    public init(
        tupleVocabSize: Int = 512,
        patternEmbeddingDim: Int = 32,
        convChannels: Int = 48,
        convLayers: Int = 2
    ) {
        self.tupleVocabSize = max(4, tupleVocabSize)
        self.patternEmbeddingDim = max(4, patternEmbeddingDim)
        self.convChannels = max(4, convChannels)
        self.convLayers = max(1, convLayers)
    }
}

public struct LudiiSpatialPatternConfig: Sendable, Codable, Equatable {
    public let geometry: BoardGeometry
    public let inputChannels: Int
    public let pattern: LudiiPatternSpec
    public let heads: MultiGameConvHeadDims

    public var policyDim: Int { heads.policyDim }

    public init(
        geometry: BoardGeometry = BoardGeometry(width: 7, height: 7),
        inputChannels: Int = 12,
        pattern: LudiiPatternSpec = LudiiPatternSpec(),
        heads: MultiGameConvHeadDims = MultiGameConvHeadDims(policyDim: 49)
    ) {
        self.geometry = geometry
        self.inputChannels = max(1, inputChannels)
        self.pattern = pattern
        self.heads = heads
    }
}

public struct LudiiSpatialOutput {
    public let policyLogits: MLXArray
    public let value: MLXArray

    public init(policyLogits: MLXArray, value: MLXArray) {
        self.policyLogits = policyLogits
        self.value = value
    }
}

final class LudiiSpatialPatternBank: Module {
    @ModuleInfo(key: "conv_1x1") var conv1x1: Conv2d
    @ModuleInfo(key: "conv_3x3") var conv3x3: Conv2d
    @ModuleInfo(key: "conv_1x3") var conv1x3: Conv2d
    @ModuleInfo(key: "conv_3x1") var conv3x1: Conv2d
    @ModuleInfo(key: "proj") var proj: Conv2d
    @ModuleInfo(key: "norm") var norm: BatchNorm

    init(inputChannels: Int, convChannels: Int) {
        let bankCh = max(2, convChannels / 4)
        _conv1x1.wrappedValue = Conv2d(inputChannels: inputChannels, outputChannels: bankCh, kernelSize: 1, bias: false)
        _conv3x3.wrappedValue = Conv2d(inputChannels: inputChannels, outputChannels: bankCh, kernelSize: 3, padding: 1, bias: false)
        _conv1x3.wrappedValue = Conv2d(
            inputChannels: inputChannels, outputChannels: bankCh,
            kernelSize: IntOrPair((1, 3)), padding: IntOrPair((0, 1)), bias: false
        )
        _conv3x1.wrappedValue = Conv2d(
            inputChannels: inputChannels, outputChannels: bankCh,
            kernelSize: IntOrPair((3, 1)), padding: IntOrPair((1, 0)), bias: false
        )
        _proj.wrappedValue = Conv2d(inputChannels: bankCh * 4, outputChannels: convChannels, kernelSize: 1, bias: false)
        _norm.wrappedValue = BatchNorm(featureCount: convChannels)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let merged = MLX.concatenated([conv1x1(x), conv3x3(x), conv1x3(x), conv3x1(x)], axis: -1)
        return MLXNN.silu(norm(proj(merged)))
    }
}

final class LudiiSpatialConvBlock: Module {
    @ModuleInfo(key: "conv") var conv: Conv2d
    @ModuleInfo(key: "bn") var bn: BatchNorm

    init(channels: Int) {
        _conv.wrappedValue = Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: 3, padding: 1, bias: false)
        _bn.wrappedValue = BatchNorm(featureCount: channels)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        x + MLXNN.silu(bn(conv(x)))
    }
}

public final class LudiiSpatialPatternModel: Module {
    public let config: LudiiSpatialPatternConfig

    @ModuleInfo(key: "pattern_bank") var patternBank: LudiiSpatialPatternBank
    @ModuleInfo(key: "tuple_embed") var tupleEmbed: Embedding
    @ModuleInfo(key: "tuple_gate") var tupleGate: Linear
    @ModuleInfo(key: "conv_blocks") var convBlocks: [LudiiSpatialConvBlock]
    @ModuleInfo(key: "pol_conv") var polConv: Conv2d
    @ModuleInfo(key: "pol_bn") var polBN: BatchNorm
    @ModuleInfo(key: "pol_linear") var polLinear: Linear
    @ModuleInfo(key: "val_fc1") var valFc1: Linear
    @ModuleInfo(key: "val_out") var valOut: Linear

    public init(config: LudiiSpatialPatternConfig) {
        self.config = config
        let p = config.pattern
        let h = config.heads
        _patternBank.wrappedValue = LudiiSpatialPatternBank(inputChannels: config.inputChannels, convChannels: p.convChannels)
        _tupleEmbed.wrappedValue = Embedding(embeddingCount: p.tupleVocabSize, dimensions: p.patternEmbeddingDim)
        _tupleGate.wrappedValue = Linear(p.patternEmbeddingDim, p.convChannels)
        _convBlocks.wrappedValue = (0 ..< p.convLayers).map { _ in LudiiSpatialConvBlock(channels: p.convChannels) }
        _polConv.wrappedValue = Conv2d(inputChannels: p.convChannels, outputChannels: h.policyChannels, kernelSize: 1, bias: false)
        _polBN.wrappedValue = BatchNorm(featureCount: h.policyChannels)
        _polLinear.wrappedValue = Linear(config.geometry.squareCount * h.policyChannels, h.policyDim)
        _valFc1.wrappedValue = Linear(p.convChannels + p.patternEmbeddingDim, h.valueHiddenDim)
        _valOut.wrappedValue = Linear(h.valueHiddenDim, 1)
        super.init()
        self.train(false)
    }

    public func callAsFunction(_ boardPlanesNHWC: MLXArray, patternIDs: MLXArray? = nil) -> LudiiSpatialOutput {
        let b = boardPlanesNHWC.dim(0)
        let p = config.pattern
        var h = patternBank(boardPlanesNHWC.asType(.float32))
        let patVec: MLXArray
        if let patternIDs {
            patVec = MLX.mean(tupleEmbed(patternIDs.asType(.int32)).asType(.float32), axis: 1)
        } else {
            patVec = MLXArray.zeros([b, p.patternEmbeddingDim], dtype: .float32)
        }
        h = h + MLXNN.silu(tupleGate(patVec)).reshaped(b, 1, 1, p.convChannels)
        for block in convBlocks { h = block(h) }
        let policyLogits = polLinear(MLXNN.silu(polBN(polConv(h))).reshaped(b, -1))
        let valIn = MLX.concatenated([MLX.mean(h, axes: [1, 2]), patVec], axis: -1)
        let value = MLX.tanh(valOut(MLXNN.silu(valFc1(valIn))))
        return LudiiSpatialOutput(policyLogits: policyLogits, value: value)
    }

    public func evaluate(
        boardPlanesNHWC: MLXArray, patternIDs: MLXArray? = nil
    ) throws(MultiGameModelError) -> [MultiGameEvaluation] {
        try MultiGameMLXHelpers.validateBoardNHWC(
            boardPlanesNHWC, geometry: config.geometry, channels: config.inputChannels
        )
        if let patternIDs {
            guard patternIDs.ndim == 2, patternIDs.dim(0) == boardPlanesNHWC.dim(0), patternIDs.dim(1) >= 1 else {
                throw .invalidTensorShape(
                    "Expected patternIDs shape [\(boardPlanesNHWC.dim(0)), M], got \(patternIDs.shape)"
                )
            }
            let minMax = [MLX.min(patternIDs), MLX.max(patternIDs)]
            MLX.eval(minMax)
            let lo = Int(minMax[0].item(Int32.self))
            let hi = Int(minMax[1].item(Int32.self))
            guard lo >= 0, hi < config.pattern.tupleVocabSize else {
                throw .invalidTensorShape(
                    "patternIDs out of range [\(lo), \(hi)] for tupleVocabSize \(config.pattern.tupleVocabSize)"
                )
            }
        }
        let out = self(boardPlanesNHWC, patternIDs: patternIDs)
        return MultiGameMLXHelpers.extractEvaluations(
            output: CrazyAraOutput(policyLogits: out.policyLogits, value: out.value),
            batchSize: boardPlanesNHWC.dim(0),
            policyDim: config.heads.policyDim,
            ecosystem: .ludii
        )
    }
}
