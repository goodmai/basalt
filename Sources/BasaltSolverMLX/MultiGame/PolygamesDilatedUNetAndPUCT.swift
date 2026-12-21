import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN

public struct PolygamesGameSpec: Sendable, Codable, Equatable, Hashable {
    public let height, width, boardPlanes, actionPlanes: Int
    public var geometry: BoardGeometry { BoardGeometry(width: width, height: height) }
    public var squareCount: Int { height * width }
    public var policyDim: Int { height * width * actionPlanes }
    public init(height: Int, width: Int, boardPlanes: Int, actionPlanes: Int = 1) {
        self.height = max(1, height); self.width = max(1, width); self.boardPlanes = max(1, boardPlanes); self.actionPlanes = max(1, actionPlanes)
    }
}
public enum PolygamesGameFamily: String, Sendable, Codable, CaseIterable, Equatable {
    case hex7, hex11, havannah, othello, breakthrough, amazons, connect4, linesOfAction, surakarta

    public var spec: PolygamesGameSpec {
        switch self {
        case .hex7: PolygamesGameSpec(height: 7, width: 7, boardPlanes: 5, actionPlanes: 1)
        case .hex11: PolygamesGameSpec(height: 11, width: 11, boardPlanes: 5, actionPlanes: 1)
        case .havannah: PolygamesGameSpec(height: 15, width: 15, boardPlanes: 6, actionPlanes: 1)
        case .othello: PolygamesGameSpec(height: 8, width: 8, boardPlanes: 4, actionPlanes: 1)
        case .breakthrough: PolygamesGameSpec(height: 8, width: 8, boardPlanes: 4, actionPlanes: 3)
        case .amazons: PolygamesGameSpec(height: 10, width: 10, boardPlanes: 5, actionPlanes: 1)
        case .connect4: PolygamesGameSpec(height: 6, width: 7, boardPlanes: 4, actionPlanes: 1)
        case .linesOfAction: PolygamesGameSpec(height: 8, width: 8, boardPlanes: 4, actionPlanes: 8)
        case .surakarta: PolygamesGameSpec(height: 6, width: 6, boardPlanes: 4, actionPlanes: 8)
        }
    }

    public var height: Int { spec.height }; public var width: Int { spec.width }
    public var boardPlanes: Int { spec.boardPlanes }; public var actionPlanes: Int { spec.actionPlanes }
    public var geometry: BoardGeometry { spec.geometry }; public var policyDim: Int { spec.policyDim }
}

public protocol PolygamesSpatialEvaluator {
    var inputChannels: Int { get }
    func forwardSpatial(_ xNHWC: MLXArray) -> PolygamesPUCTOutput
}

extension PolygamesResNetModel: PolygamesSpatialEvaluator {
    public var inputChannels: Int { config.inputChannels }
    public func forwardSpatial(_ xNHWC: MLXArray) -> PolygamesPUCTOutput { self(xNHWC) }
}

public struct PolygamesSpatialHeadConfig: Sendable, Codable, Equatable {
    public let actionPlanes, policyChannels, valueChannels, valueHiddenDim: Int
    public init(actionPlanes: Int = 1, policyChannels: Int = 8, valueChannels: Int = 8, valueHiddenDim: Int = 32) {
        self.actionPlanes = max(1, actionPlanes); self.policyChannels = max(1, policyChannels); self.valueChannels = max(1, valueChannels); self.valueHiddenDim = max(4, valueHiddenDim)
    }
}

final class PolygamesConvBlock: Module {
    @ModuleInfo(key: "conv1") var conv1: Conv2d
    @ModuleInfo(key: "bn1") var bn1: BatchNorm
    @ModuleInfo(key: "conv2") var conv2: Conv2d
    @ModuleInfo(key: "bn2") var bn2: BatchNorm
    let residual: Bool

    init(inChannels: Int, outChannels: Int, kernelSize: Int = 3, dilation: Int = 1, residual: Bool = false) {
        let half = kernelSize / 2
        self.residual = residual
        _conv1.wrappedValue = Conv2d(inputChannels: inChannels, outputChannels: outChannels, kernelSize: IntOrPair(kernelSize), padding: IntOrPair(dilation * half), dilation: IntOrPair(dilation), bias: false)
        _bn1.wrappedValue = BatchNorm(featureCount: outChannels)
        _conv2.wrappedValue = Conv2d(inputChannels: outChannels, outputChannels: outChannels, kernelSize: IntOrPair(kernelSize), padding: IntOrPair(half), bias: false)
        _bn2.wrappedValue = BatchNorm(featureCount: outChannels)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = bn2(conv2(MLXNN.relu(bn1(conv1(x)))))
        return MLXNN.relu(residual ? x + y : y)
    }
}

final class PolygamesSpatialHeads: Module {
    @ModuleInfo(key: "pol_conv") var polConv: Conv2d
    @ModuleInfo(key: "pol_bn") var polBN: BatchNorm
    @ModuleInfo(key: "pol_head") var polHead: Conv2d
    @ModuleInfo(key: "val_conv") var valConv: Conv2d
    @ModuleInfo(key: "val_bn") var valBN: BatchNorm
    @ModuleInfo(key: "val_fc1") var valFc1: Linear
    @ModuleInfo(key: "val_out") var valOut: Linear

    init(channels: Int, config: PolygamesSpatialHeadConfig) {
        _polConv.wrappedValue = Conv2d(inputChannels: channels, outputChannels: config.policyChannels, kernelSize: 1, bias: false)
        _polBN.wrappedValue = BatchNorm(featureCount: config.policyChannels)
        _polHead.wrappedValue = Conv2d(inputChannels: config.policyChannels, outputChannels: config.actionPlanes, kernelSize: 1, bias: true)
        _valConv.wrappedValue = Conv2d(inputChannels: channels, outputChannels: config.valueChannels, kernelSize: 1, bias: false)
        _valBN.wrappedValue = BatchNorm(featureCount: config.valueChannels)
        _valFc1.wrappedValue = Linear(config.valueChannels * 2, config.valueHiddenDim)
        _valOut.wrappedValue = Linear(config.valueHiddenDim, 1)
        super.init()
    }

    func callAsFunction(_ features: MLXArray) -> PolygamesPUCTOutput {
        let policyLogits = polHead(MLXNN.relu(polBN(polConv(features)))).reshaped(features.dim(0), -1)
        let valMap = MLXNN.relu(valBN(valConv(features)))
        let pooled = MLX.concatenated([MLX.mean(valMap, axes: [1, 2]), MLX.max(valMap, axes: [1, 2])], axis: -1)
        return PolygamesPUCTOutput(policyLogits: policyLogits, value: MLX.tanh(valOut(MLXNN.relu(valFc1(pooled)))))
    }
}

public struct PolygamesDilatedResNetConfig: Sendable, Codable, Equatable {
    public let inputChannels, channels, kernelSize: Int
    public let dilationSchedule: [Int]
    public let heads: PolygamesSpatialHeadConfig
    public init(
        inputChannels: Int = 8, channels: Int = 32, dilationSchedule: [Int] = [1, 2, 1],
        kernelSize: Int = 3, heads: PolygamesSpatialHeadConfig = PolygamesSpatialHeadConfig()
    ) {
        self.inputChannels = max(1, inputChannels); self.channels = max(4, channels)
        let clean = dilationSchedule.map { max(1, $0) }
        self.dilationSchedule = clean.isEmpty ? [1] : clean
        let k = max(1, kernelSize)
        self.kernelSize = k.isMultiple(of: 2) ? k + 1 : k; self.heads = heads
    }
}

public final class PolygamesDilatedResNetModel: Module, PolygamesSpatialEvaluator {
    public let config: PolygamesDilatedResNetConfig
    public var inputChannels: Int { config.inputChannels }
    @ModuleInfo(key: "stem_conv") var stemConv: Conv2d
    @ModuleInfo(key: "stem_bn") var stemBN: BatchNorm
    @ModuleInfo(key: "blocks") var blocks: [PolygamesConvBlock]
    @ModuleInfo(key: "heads") var spatialHeads: PolygamesSpatialHeads

    public init(config: PolygamesDilatedResNetConfig) {
        self.config = config
        _stemConv.wrappedValue = Conv2d(inputChannels: config.inputChannels, outputChannels: config.channels, kernelSize: IntOrPair(config.kernelSize), padding: IntOrPair(config.kernelSize / 2), bias: false)
        _stemBN.wrappedValue = BatchNorm(featureCount: config.channels)
        _blocks.wrappedValue = config.dilationSchedule.map { PolygamesConvBlock(inChannels: config.channels, outChannels: config.channels, kernelSize: config.kernelSize, dilation: $0, residual: true) }
        _spatialHeads.wrappedValue = PolygamesSpatialHeads(channels: config.channels, config: config.heads)
        super.init()
        self.train(false)
    }

    public func callAsFunction(_ xNHWC: MLXArray) -> PolygamesPUCTOutput {
        var h = MLXNN.relu(stemBN(stemConv(xNHWC.asType(.float32))))
        for block in blocks { h = block(h) }
        return spatialHeads(h)
    }

    public func forwardSpatial(_ xNHWC: MLXArray) -> PolygamesPUCTOutput { self(xNHWC) }
    public func evaluate(boardPlanesNHWC: MLXArray) throws(MultiGameModelError) -> [MultiGameEvaluation] {
        try SpatialBoardEncoder.evaluateSpatial(self, boardPlanesNHWC: boardPlanesNHWC, actionPlanes: config.heads.actionPlanes)
    }
}

public struct PolygamesUNetConfig: Sendable, Codable, Equatable {
    public let inputChannels, baseChannels, depth, channelMultiplier: Int
    public let heads: PolygamesSpatialHeadConfig
    public init(
        inputChannels: Int = 8, baseChannels: Int = 16, depth: Int = 2,
        channelMultiplier: Int = 2, heads: PolygamesSpatialHeadConfig = PolygamesSpatialHeadConfig()
    ) {
        self.inputChannels = max(1, inputChannels); self.baseChannels = max(4, baseChannels)
        self.depth = min(4, max(1, depth)); self.channelMultiplier = min(2, max(1, channelMultiplier)); self.heads = heads
    }
}

public final class PolygamesUNetModel: Module, PolygamesSpatialEvaluator {
    public let config: PolygamesUNetConfig
    public var inputChannels: Int { config.inputChannels }
    @ModuleInfo(key: "enc_blocks") var encBlocks: [PolygamesConvBlock]
    @ModuleInfo(key: "down_convs") var downConvs: [Conv2d]
    @ModuleInfo(key: "down_bns") var downBNs: [BatchNorm]
    @ModuleInfo(key: "bottleneck") var bottleneck: PolygamesConvBlock
    @ModuleInfo(key: "upsample") var upsample: Upsample
    @ModuleInfo(key: "dec_blocks") var decBlocks: [PolygamesConvBlock]
    @ModuleInfo(key: "heads") var spatialHeads: PolygamesSpatialHeads

    public init(config: PolygamesUNetConfig) {
        self.config = config
        var widths: [Int] = [], ch = config.baseChannels
        for _ in 0 ... config.depth { widths.append(ch); ch *= config.channelMultiplier }
        _encBlocks.wrappedValue = (0 ..< config.depth).map { PolygamesConvBlock(inChannels: $0 == 0 ? config.inputChannels : widths[$0], outChannels: widths[$0]) }
        _downConvs.wrappedValue = (0 ..< config.depth).map { Conv2d(inputChannels: widths[$0], outputChannels: widths[$0 + 1], kernelSize: 3, stride: 2, padding: 1, bias: false) }
        _downBNs.wrappedValue = (0 ..< config.depth).map { BatchNorm(featureCount: widths[$0 + 1]) }
        _bottleneck.wrappedValue = PolygamesConvBlock(inChannels: widths[config.depth], outChannels: widths[config.depth])
        _upsample.wrappedValue = Upsample(scaleFactor: [2.0, 2.0], mode: .nearest)
        _decBlocks.wrappedValue = (0 ..< config.depth).map { PolygamesConvBlock(inChannels: widths[$0 + 1] + widths[$0], outChannels: widths[$0]) }
        _spatialHeads.wrappedValue = PolygamesSpatialHeads(channels: widths[0], config: config.heads)
        super.init()
        self.train(false)
    }

    public func callAsFunction(_ xNHWC: MLXArray) -> PolygamesPUCTOutput {
        var h = xNHWC.asType(.float32), skips: [MLXArray] = []
        for level in 0 ..< encBlocks.count {
            h = encBlocks[level](h); skips.append(h)
            h = MLXNN.relu(downBNs[level](downConvs[level](h)))
        }
        h = bottleneck(h)
        for level in stride(from: encBlocks.count - 1, through: 0, by: -1) {
            let skip = skips[level]
            let aligned = Self.matchSpatialSize(upsample(h), targetHeight: skip.dim(1), targetWidth: skip.dim(2))
            h = decBlocks[level](MLX.concatenated([aligned, skip], axis: -1))
        }
        return spatialHeads(h)
    }
}

extension PolygamesUNetModel {
    public func forwardSpatial(_ xNHWC: MLXArray) -> PolygamesPUCTOutput { self(xNHWC) }
    public func evaluate(boardPlanesNHWC: MLXArray) throws(MultiGameModelError) -> [MultiGameEvaluation] {
        try SpatialBoardEncoder.evaluateSpatial(self, boardPlanesNHWC: boardPlanesNHWC, actionPlanes: config.heads.actionPlanes)
    }
    public static func matchSpatialSize(_ x: MLXArray, targetHeight: Int, targetWidth: Int) -> MLXArray {
        var h = x
        let curH = h.dim(1), curW = h.dim(2)
        if curH > targetHeight { h = h[0..., 0 ..< targetHeight, 0..., 0...] }
        else if curH < targetHeight { h = MLX.padded(h, widths: [0, IntOrPair((0, targetHeight - curH)), 0, 0]) }
        if curW > targetWidth { h = h[0..., 0..., 0 ..< targetWidth, 0...] }
        else if curW < targetWidth { h = MLX.padded(h, widths: [0, 0, IntOrPair((0, targetWidth - curW)), 0]) }
        return h
    }
}

public enum SpatialBoardSymmetry: Int, Sendable, CaseIterable, Equatable {
    case identity = 0, rot90 = 1, rot180 = 2, rot270 = 3
    case flipHorizontal = 4, flipVertical = 5, transpose = 6, antiTranspose = 7
    public var inverse: SpatialBoardSymmetry { self == .rot90 ? .rot270 : (self == .rot270 ? .rot90 : self) }
    public var swapsAxes: Bool { self == .rot90 || self == .rot270 || self == .transpose || self == .antiTranspose }
    public func transformedSize(height: Int, width: Int) -> (height: Int, width: Int) { swapsAxes ? (width, height) : (height, width) }
    public static func shapePreserving(height: Int, width: Int) -> [SpatialBoardSymmetry] {
        height == width ? allCases : [.identity, .rot180, .flipHorizontal, .flipVertical]
    }
    public func mapCoordinate(row: Int, col: Int, height: Int, width: Int) -> (row: Int, col: Int) {
        switch self {
        case .identity: (row, col)
        case .rot90: (col, height - 1 - row)
        case .rot180: (height - 1 - row, width - 1 - col)
        case .rot270: (width - 1 - col, row)
        case .flipHorizontal: (row, width - 1 - col)
        case .flipVertical: (height - 1 - row, col)
        case .transpose: (col, row)
        case .antiTranspose: (width - 1 - col, height - 1 - row)
        }
    }
}

public enum SpatialBoardEncoder {
    public static func validateDynamicNHWC(_ x: MLXArray, channels: Int) throws(MultiGameModelError) {
        guard x.ndim == 4, x.dim(0) >= 1, x.dim(1) >= 1, x.dim(2) >= 1, x.dim(3) == channels else {
            throw .invalidTensorShape("Expected NHWC tensor [B, H, W, \(channels)], got \(x.shape)")
        }
    }
    static func evaluateSpatial<Model: PolygamesSpatialEvaluator>(
        _ model: Model, boardPlanesNHWC: MLXArray, actionPlanes: Int
    ) throws(MultiGameModelError) -> [MultiGameEvaluation] {
        try validateDynamicNHWC(boardPlanesNHWC, channels: model.inputChannels)
        let out = model.forwardSpatial(boardPlanesNHWC)
        return MultiGameMLXHelpers.extractEvaluations(
            output: CrazyAraOutput(policyLogits: out.policyLogits, value: out.value),
            batchSize: boardPlanesNHWC.dim(0), policyDim: boardPlanesNHWC.dim(1) * boardPlanesNHWC.dim(2) * actionPlanes, ecosystem: .polygames
        )
    }
    public static func encodeNHWC(planes: [Float], boardPlanes: Int, height: Int, width: Int) throws(MultiGameModelError) -> MLXArray {
        try encodeBatchNHWC(batchPlanes: [planes], boardPlanes: boardPlanes, height: height, width: width)
    }
    public static func encodeBatchNHWC(batchPlanes: [[Float]], boardPlanes: Int, height: Int, width: Int) throws(MultiGameModelError) -> MLXArray {
        guard !batchPlanes.isEmpty, boardPlanes >= 1, height >= 1, width >= 1 else { throw .invalidTensorShape("Invalid board encoding dimensions") }
        let expected = boardPlanes * height * width
        var flat: [Float] = []
        flat.reserveCapacity(batchPlanes.count * expected)
        for planes in batchPlanes {
            guard planes.count == expected else { throw .invalidTensorShape("Expected \(expected) floats, got \(planes.count)") }
            flat.append(contentsOf: planes)
        }
        return MLXArray(flat).reshaped(batchPlanes.count, boardPlanes, height, width).transposed(0, 2, 3, 1)
    }
    public static func transformNHWC(_ xNHWC: MLXArray, symmetry: SpatialBoardSymmetry) -> MLXArray {
        switch symmetry {
        case .identity: xNHWC
        case .rot90: xNHWC.transposed(0, 2, 1, 3)[0..., 0..., .stride(by: -1), 0...]
        case .rot180: xNHWC[0..., .stride(by: -1), .stride(by: -1), 0...]
        case .rot270: xNHWC.transposed(0, 2, 1, 3)[0..., .stride(by: -1), 0..., 0...]
        case .flipHorizontal: xNHWC[0..., 0..., .stride(by: -1), 0...]
        case .flipVertical: xNHWC[0..., .stride(by: -1), 0..., 0...]
        case .transpose: xNHWC.transposed(0, 2, 1, 3)
        case .antiTranspose: xNHWC.transposed(0, 2, 1, 3)[0..., .stride(by: -1), .stride(by: -1), 0...]
        }
    }
    public static func inverseTransformNHWC(_ xNHWC: MLXArray, symmetry: SpatialBoardSymmetry) -> MLXArray { transformNHWC(xNHWC, symmetry: symmetry.inverse) }
    public static func transformBoardPlanes(
        _ planes: [Float], boardPlanes: Int, height: Int, width: Int, symmetry: SpatialBoardSymmetry
    ) -> [Float] {
        let spatial = height * width
        guard planes.count == boardPlanes * spatial else { return planes }
        let outW = symmetry.transformedSize(height: height, width: width).width
        var out = [Float](repeating: 0, count: planes.count)
        for p in 0 ..< boardPlanes {
            let base = p * spatial
            for r in 0 ..< height {
                for c in 0 ..< width {
                    let m = symmetry.mapCoordinate(row: r, col: c, height: height, width: width)
                    out[base + m.row * outW + m.col] = planes[base + r * width + c]
                }
            }
        }
        return out
    }
    public static func inverseTransformBoardPlanes(
        _ transformed: [Float], boardPlanes: Int, height: Int, width: Int, symmetry: SpatialBoardSymmetry
    ) -> [Float] {
        let s = symmetry.transformedSize(height: height, width: width)
        return transformBoardPlanes(transformed, boardPlanes: boardPlanes, height: s.height, width: s.width, symmetry: symmetry.inverse)
    }
    public static func transformPolicy(_ policy: [Float], height: Int, width: Int, symmetry: SpatialBoardSymmetry) -> [Float] {
        transformBoardPlanes(policy, boardPlanes: 1, height: height, width: width, symmetry: symmetry)
    }
    public static func inverseTransformPolicy(_ transformed: [Float], height: Int, width: Int, symmetry: SpatialBoardSymmetry) -> [Float] {
        inverseTransformBoardPlanes(transformed, boardPlanes: 1, height: height, width: width, symmetry: symmetry)
    }
}

public struct PolygamesStepOutcome<State: Sendable>: Sendable {
    public let state: State
    public let playerChanged: Bool
    public init(state: State, playerChanged: Bool = true) { self.state = state; self.playerChanged = playerChanged }
}

public protocol PolygamesSearchState: Sendable {
    var height: Int { get }; var width: Int { get }; var boardPlanes: Int { get }
    var isTerminal: Bool { get }; var terminalValue: Float { get }; var legalMask: [Bool] { get }
    func encodeBoardPlanes() -> [Float]
    func stepping(action: Int) -> PolygamesStepOutcome<Self>
}

public enum PolygamesPUCTError: Error, Sendable, Equatable {
    case noLegalActions, policyDimensionMismatch(expected: Int, actual: Int), modelError(MultiGameModelError)
}

public struct PolygamesPUCTOptions: Sendable, Codable, Equatable {
    public let rootSymmetryAveraging, leafSymmetryAveraging: Bool
    public let dirichletAlpha, dirichletEpsilon: Float
    public let seed: UInt64
    public init(rootSymmetryAveraging: Bool = true, leafSymmetryAveraging: Bool = false, dirichletAlpha: Float = 0.0, dirichletEpsilon: Float = 0.0, seed: UInt64 = 1) {
        self.rootSymmetryAveraging = rootSymmetryAveraging; self.leafSymmetryAveraging = leafSymmetryAveraging
        self.dirichletAlpha = max(0, dirichletAlpha); self.dirichletEpsilon = min(1, max(0, dirichletEpsilon)); self.seed = seed
    }
}

public struct PolygamesPUCTConfig: Sendable, Codable, Equatable {
    public let simulations, batchSize: Int
    public let cPuct, virtualLoss, temperature: Float
    public let options: PolygamesPUCTOptions
    public var rootSymmetryAveraging: Bool { options.rootSymmetryAveraging }
    public var leafSymmetryAveraging: Bool { options.leafSymmetryAveraging }
    public var seed: UInt64 { options.seed }
    public init(simulations: Int = 32, batchSize: Int = 4, cPuct: Float = 1.5, virtualLoss: Float = 1.0, temperature: Float = 1.0, options: PolygamesPUCTOptions = PolygamesPUCTOptions()) {
        self.simulations = max(1, simulations); self.batchSize = max(1, batchSize)
        self.cPuct = max(0.01, cPuct); self.virtualLoss = max(0, virtualLoss); self.temperature = max(0, temperature); self.options = options
    }
}

public struct PolygamesPUCTResult: Sendable, Equatable {
    public let selectedAction, evaluationsRun: Int
    public let actionProbabilities: [Float]
    public let visitCounts: [Int]
    public let rootValue: Float
    public init(selectedAction: Int, actionProbabilities: [Float], visitCounts: [Int], rootValue: Float, evaluationsRun: Int) {
        self.selectedAction = selectedAction; self.actionProbabilities = actionProbabilities
        self.visitCounts = visitCounts; self.rootValue = rootValue; self.evaluationsRun = evaluationsRun
    }
}

struct PolygamesPUCTNode<State: PolygamesSearchState> {
    let state: State
    let actionFromParent: Int
    let playerChangedFromParent: Bool
    let prior: Float
    var visits = 0, virtualLossCount = 0
    var valueSum: Float = 0
    var isExpanded = false
    var children: [Int] = []
}

struct PolygamesSymmetryBatch {
    let rawLogits, rawValues: [Float]
    let batchSize, policyDim, height, width: Int
    let symmetries: [SpatialBoardSymmetry]
}

public struct PolygamesSymmetricPUCTDriver<Evaluator: PolygamesSpatialEvaluator> {
    public let evaluator: Evaluator
    public let config: PolygamesPUCTConfig
    public init(evaluator: Evaluator, config: PolygamesPUCTConfig = PolygamesPUCTConfig()) {
        self.evaluator = evaluator; self.config = config
    }

    public func evaluateStates<State: PolygamesSearchState>(
        _ states: [State], averageSymmetries: Bool
    ) throws(PolygamesPUCTError) -> [(logits: [Float], value: Float)] {
        guard let sample = states.first else { return [] }
        let batchNHWC: MLXArray
        do {
            batchNHWC = try SpatialBoardEncoder.encodeBatchNHWC(
                batchPlanes: states.map { $0.encodeBoardPlanes() },
                boardPlanes: sample.boardPlanes, height: sample.height, width: sample.width
            )
        } catch { throw .modelError(error) }
        let symmetries = averageSymmetries ? SpatialBoardSymmetry.shapePreserving(height: sample.height, width: sample.width) : [.identity]
        let stacked = symmetries.count == 1 ? batchNHWC : MLX.concatenated(symmetries.map { SpatialBoardEncoder.transformNHWC(batchNHWC, symmetry: $0) }, axis: 0)
        let output = evaluator.forwardSpatial(stacked)
        MLX.eval(output.policyLogits, output.value)
        return Self.aggregateSymmetryOutputs(PolygamesSymmetryBatch(
            rawLogits: output.policyLogits.asArray(Float.self), rawValues: output.value.asArray(Float.self),
            batchSize: states.count, policyDim: output.policyLogits.dim(1),
            height: sample.height, width: sample.width, symmetries: symmetries
        ))
    }

    public func search<State: PolygamesSearchState>(root: State) throws(PolygamesPUCTError) -> PolygamesPUCTResult {
        let rootMask = root.legalMask
        guard !root.isTerminal, rootMask.contains(true) else { throw .noLegalActions }
        var nodes = [PolygamesPUCTNode(state: root, actionFromParent: -1, playerChangedFromParent: false, prior: 1.0)]
        var rng = EnvRNG(seed: config.seed)
        let rootEval = try evaluateStates([root], averageSymmetries: config.rootSymmetryAveraging)[0]
        guard rootEval.logits.count == rootMask.count else { throw .policyDimensionMismatch(expected: rootMask.count, actual: rootEval.logits.count) }
        var priors = Self.maskedSoftmax(logits: rootEval.logits, legalMask: rootMask)
        if config.options.dirichletEpsilon > 0 {
            priors = Self.mixExplorationNoise(priors: priors, legalMask: rootMask, epsilon: config.options.dirichletEpsilon, rng: &rng)
        }
        Self.expandNode(index: 0, priors: priors, legalMask: rootMask, nodes: &nodes)
        nodes[0].visits = 1; nodes[0].valueSum = rootEval.value
        var evaluations = 1, completed = 0
        while completed < config.simulations {
            let wave = min(config.batchSize, config.simulations - completed)
            evaluations += try runSimulationWave(waveSize: wave, nodes: &nodes)
            completed += wave
        }
        return finalizeResult(nodes: nodes, actionCount: rootMask.count, evaluations: evaluations, rng: &rng)
    }
}

extension PolygamesSymmetricPUCTDriver {
    private static func aggregateSymmetryOutputs(_ batch: PolygamesSymmetryBatch) -> [(logits: [Float], value: Float)] {
        let invCount = 1.0 / Float(batch.symmetries.count), spatialMatch = batch.policyDim == batch.height * batch.width
        return (0 ..< batch.batchSize).map { b in
            var accLogits = [Float](repeating: 0, count: batch.policyDim), accValue: Float = 0
            for (sIdx, sym) in batch.symmetries.enumerated() {
                let row = sIdx * batch.batchSize + b
                accValue += batch.rawValues[row]
                let slice = Array(batch.rawLogits[row * batch.policyDim ..< (row + 1) * batch.policyDim])
                let aligned = (sym == .identity || !spatialMatch) ? slice : SpatialBoardEncoder.inverseTransformPolicy(slice, height: batch.height, width: batch.width, symmetry: sym)
                for i in 0 ..< batch.policyDim { accLogits[i] += aligned[i] }
            }
            return (logits: accLogits.map { $0 * invCount }, value: accValue * invCount)
        }
    }
    private func runSimulationWave<State: PolygamesSearchState>(waveSize: Int, nodes: inout [PolygamesPUCTNode<State>]) throws(PolygamesPUCTError) -> Int {
        var uniqueLeaves: [Int] = [], leafPaths: [Int: [[Int]]] = [:], terminalBackups: [([Int], Float)] = []
        for _ in 0 ..< waveSize {
            let path = selectLeafPath(nodes: &nodes), leaf = path[path.count - 1], st = nodes[leaf].state
            if st.isTerminal || !st.legalMask.contains(true) {
                terminalBackups.append((path, st.terminalValue))
            } else {
                if leafPaths[leaf] == nil { uniqueLeaves.append(leaf) }
                leafPaths[leaf, default: []].append(path)
            }
        }
        if !uniqueLeaves.isEmpty {
            let evals = try evaluateStates(uniqueLeaves.map { nodes[$0].state }, averageSymmetries: config.leafSymmetryAveraging)
            for (offset, leaf) in uniqueLeaves.enumerated() {
                let mask = nodes[leaf].state.legalMask
                guard evals[offset].logits.count == mask.count else { throw .policyDimensionMismatch(expected: mask.count, actual: evals[offset].logits.count) }
                Self.expandNode(index: leaf, priors: Self.maskedSoftmax(logits: evals[offset].logits, legalMask: mask), legalMask: mask, nodes: &nodes)
                for path in leafPaths[leaf] ?? [] { Self.backup(path: path, leafValue: evals[offset].value, nodes: &nodes) }
            }
        }
        for (path, value) in terminalBackups { Self.backup(path: path, leafValue: value, nodes: &nodes) }
        return uniqueLeaves.count
    }
    private func selectLeafPath<State: PolygamesSearchState>(nodes: inout [PolygamesPUCTNode<State>]) -> [Int] {
        var current = 0, path = [0]
        nodes[0].virtualLossCount += 1
        while nodes[current].isExpanded && !nodes[current].children.isEmpty {
            let sqrtParent = Foundation.sqrt(Float(max(1, nodes[current].visits + nodes[current].virtualLossCount)))
            var bestChild = nodes[current].children[0], bestScore = -Float.infinity
            for childIdx in nodes[current].children {
                let c = nodes[childIdx], n = c.visits + c.virtualLossCount
                let parentVal = (c.playerChangedFromParent ? -c.valueSum : c.valueSum) - Float(c.virtualLossCount) * config.virtualLoss
                let score = (n > 0 ? parentVal / Float(n) : 0) + config.cPuct * c.prior * sqrtParent / Float(1 + n)
                if score > bestScore { bestScore = score; bestChild = childIdx }
            }
            current = bestChild; nodes[current].virtualLossCount += 1; path.append(current)
        }
        return path
    }
    private func finalizeResult<State: PolygamesSearchState>(nodes: [PolygamesPUCTNode<State>], actionCount: Int, evaluations: Int, rng: inout EnvRNG) -> PolygamesPUCTResult {
        var visitCounts = [Int](repeating: 0, count: actionCount)
        var bestAction = nodes[nodes[0].children[0]].actionFromParent, bestVisits = -1, bestPrior: Float = -1
        for childIdx in nodes[0].children {
            let c = nodes[childIdx]
            visitCounts[c.actionFromParent] = c.visits
            if c.visits > bestVisits || (c.visits == bestVisits && c.prior > bestPrior) {
                bestVisits = c.visits; bestPrior = c.prior; bestAction = c.actionFromParent
            }
        }
        let probs = Self.visitProbabilities(children: nodes[0].children, nodes: nodes, actionCount: actionCount, temperature: config.temperature, bestAction: bestAction)
        let selected = config.temperature <= 1e-4 ? bestAction : Self.sampleAction(probs: probs, fallback: bestAction, rng: &rng)
        return PolygamesPUCTResult(selectedAction: selected, actionProbabilities: probs, visitCounts: visitCounts, rootValue: nodes[0].visits > 0 ? nodes[0].valueSum / Float(nodes[0].visits) : 0, evaluationsRun: evaluations)
    }
}

extension PolygamesSymmetricPUCTDriver {
    static func expandNode<State: PolygamesSearchState>(index: Int, priors: [Float], legalMask: [Bool], nodes: inout [PolygamesPUCTNode<State>]) {
        guard !nodes[index].isExpanded else { return }
        let parentState = nodes[index].state
        var childIndices: [Int] = []
        for action in 0 ..< legalMask.count where legalMask[action] {
            let outcome = parentState.stepping(action: action)
            childIndices.append(nodes.count)
            nodes.append(PolygamesPUCTNode(state: outcome.state, actionFromParent: action, playerChangedFromParent: outcome.playerChanged, prior: priors[action]))
        }
        nodes[index].children = childIndices; nodes[index].isExpanded = true
    }
    static func backup<State: PolygamesSearchState>(path: [Int], leafValue: Float, nodes: inout [PolygamesPUCTNode<State>]) {
        var v = leafValue
        for pos in stride(from: path.count - 1, through: 0, by: -1) {
            let idx = path[pos]
            nodes[idx].virtualLossCount = max(0, nodes[idx].virtualLossCount - 1)
            nodes[idx].visits += 1; nodes[idx].valueSum += v
            if pos > 0 && nodes[idx].playerChangedFromParent { v = -v }
        }
    }
    public static func maskedSoftmax(logits: [Float], legalMask: [Bool]) -> [Float] {
        let n = min(logits.count, legalMask.count)
        var out = [Float](repeating: 0, count: n), maxLogit = -Float.infinity, legalCount = 0, sumExp: Float = 0
        for i in 0 ..< n where legalMask[i] {
            legalCount += 1
            if logits[i].isFinite && logits[i] > maxLogit { maxLogit = logits[i] }
        }
        guard legalCount > 0 else { return out }
        if maxLogit.isFinite {
            for i in 0 ..< n where legalMask[i] {
                let e = logits[i].isFinite ? Foundation.exp(logits[i] - maxLogit) : 0
                out[i] = e; sumExp += e
            }
        }
        if sumExp > 0 && sumExp.isFinite {
            let inv = 1.0 / sumExp
            for i in 0 ..< n where legalMask[i] { out[i] *= inv }
        } else {
            let u = 1.0 / Float(legalCount)
            for i in 0 ..< n where legalMask[i] { out[i] = u }
        }
        return out
    }
    private static func mixExplorationNoise(priors: [Float], legalMask: [Bool], epsilon: Float, rng: inout EnvRNG) -> [Float] {
        var noise = [Float](repeating: 0, count: priors.count), total: Float = 0
        for i in 0 ..< priors.count where legalMask[i] {
            let w = -Foundation.log(Float((rng.next() & 0xFFFF) + 1) / 65537.0)
            noise[i] = w; total += w
        }
        guard total > 0 else { return priors }
        return (0 ..< priors.count).map { legalMask[$0] ? (1.0 - epsilon) * priors[$0] + epsilon * (noise[$0] / total) : 0 }
    }
    private static func visitProbabilities<State: PolygamesSearchState>(
        children: [Int], nodes: [PolygamesPUCTNode<State>], actionCount: Int, temperature: Float, bestAction: Int
    ) -> [Float] {
        var probs = [Float](repeating: 0, count: actionCount)
        guard temperature > 1e-4 else { probs[bestAction] = 1.0; return probs }
        let invTemp = 1.0 / temperature
        var total: Float = 0
        for childIdx in children {
            let c = nodes[childIdx], w: Float = c.visits > 0 ? Float(Foundation.pow(Double(c.visits), Double(invTemp))) : 0
            probs[c.actionFromParent] = w; total += w
        }
        if total > 0 && total.isFinite {
            for childIdx in children { probs[nodes[childIdx].actionFromParent] /= total }
            return probs
        }
        probs[bestAction] = 1.0; return probs
    }
    private static func sampleAction(probs: [Float], fallback: Int, rng: inout EnvRNG) -> Int {
        let u = Float(rng.next() & 0x00FF_FFFF) / Float(0x0100_0000)
        var cumulative: Float = 0
        for (action, p) in probs.enumerated() where p > 0 {
            cumulative += p
            if u <= cumulative { return action }
        }
        return fallback
    }
}
