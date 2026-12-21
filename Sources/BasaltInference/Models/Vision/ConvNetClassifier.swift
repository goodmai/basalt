import BasaltCore
import Foundation
import MLX
import MLXNN

private func validateNHWCInput(
    _ x: MLXArray,
    expectedChannels: Int,
    context: String
) throws(BasaltError) {
    guard x.ndim == 4 else {
        throw BasaltError.invalidRequestStructure(
            details: "\(context): expected rank-4 NHWC tensor [B, H, W, C], got rank \(x.ndim)"
        )
    }
    let batch = x.dim(0)
    let height = x.dim(1)
    let width = x.dim(2)
    let channels = x.dim(3)
    guard batch > 0, height > 0, width > 0 else {
        throw BasaltError.invalidRequestStructure(
            details: "\(context): batch, height, and width must be positive, got [\(batch), \(height), \(width), \(channels)]"
        )
    }
    guard channels == expectedChannels else {
        throw BasaltError.invalidRequestStructure(
            details: "\(context): expected \(expectedChannels) input channels, got \(channels)"
        )
    }
}

public final class ResidualConvBlock: Module {
    public let inChannels: Int
    public let outChannels: Int
    public let stride: Int
    public let useBatchNorm: Bool

    @ModuleInfo(key: "conv1") public var conv1: Conv2d
    @ModuleInfo(key: "norm1") public var norm1: BatchNorm?
    @ModuleInfo(key: "conv2") public var conv2: Conv2d
    @ModuleInfo(key: "norm2") public var norm2: BatchNorm?
    @ModuleInfo(key: "shortcut_conv") public var shortcutConv: Conv2d?
    @ModuleInfo(key: "shortcut_norm") public var shortcutNorm: BatchNorm?

    public init(
        inChannels: Int,
        outChannels: Int,
        stride: Int = 1,
        useBatchNorm: Bool = true
    ) throws(BasaltError) {
        guard inChannels > 0, outChannels > 0, stride > 0 else {
            throw BasaltError.modelConfigurationInvalid(
                path: "residual_conv_block",
                reason: "inChannels (\(inChannels)), outChannels (\(outChannels)), and stride (\(stride)) must be positive"
            )
        }
        self.inChannels = inChannels
        self.outChannels = outChannels
        self.stride = stride
        self.useBatchNorm = useBatchNorm
        let convBias = !useBatchNorm
        self._conv1.wrappedValue = Conv2d(
            inputChannels: inChannels,
            outputChannels: outChannels,
            kernelSize: 3,
            stride: IntOrPair(stride),
            padding: 1,
            bias: convBias
        )
        self._norm1.wrappedValue = useBatchNorm ? BatchNorm(featureCount: outChannels) : nil
        self._conv2.wrappedValue = Conv2d(
            inputChannels: outChannels,
            outputChannels: outChannels,
            kernelSize: 3,
            stride: 1,
            padding: 1,
            bias: convBias
        )
        self._norm2.wrappedValue = useBatchNorm ? BatchNorm(featureCount: outChannels) : nil
        let needsProjection = stride > 1 || inChannels != outChannels
        self._shortcutConv.wrappedValue = needsProjection
            ? Conv2d(
                inputChannels: inChannels,
                outputChannels: outChannels,
                kernelSize: 1,
                stride: IntOrPair(stride),
                padding: 0,
                bias: convBias
            )
            : nil
        self._shortcutNorm.wrappedValue = (needsProjection && useBatchNorm)
            ? BatchNorm(featureCount: outChannels)
            : nil
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) throws(BasaltError) -> MLXArray {
        try validateNHWCInput(x, expectedChannels: inChannels, context: "ResidualConvBlock")
        var residual = conv1(x)
        if let norm1 {
            residual = norm1(residual)
        }
        residual = MLXNN.relu(residual)
        residual = conv2(residual)
        if let norm2 {
            residual = norm2(residual)
        }
        var skip = x
        if let shortcutConv {
            skip = shortcutConv(skip)
        }
        if let shortcutNorm {
            skip = shortcutNorm(skip)
        }
        return MLXNN.relu(residual + skip)
    }
}

public final class ConvNetImageClassifier: Module {
    public let configuration: ConvNetConfiguration

    @ModuleInfo(key: "stem_conv") public var stemConv: Conv2d
    @ModuleInfo(key: "stem_norm") public var stemNorm: BatchNorm?
    @ModuleInfo(key: "blocks") public var blocks: [ResidualConvBlock]
    @ModuleInfo(key: "classifier") public var classifier: Linear

    public init(configuration: ConvNetConfiguration) throws(BasaltError) {
        let valid = try configuration.validated()
        self.configuration = valid
        let convBias = !valid.useBatchNorm
        self._stemConv.wrappedValue = Conv2d(
            inputChannels: valid.inChannels,
            outputChannels: valid.stemChannels,
            kernelSize: 3,
            stride: 1,
            padding: 1,
            bias: convBias
        )
        self._stemNorm.wrappedValue = valid.useBatchNorm
            ? BatchNorm(featureCount: valid.stemChannels)
            : nil
        var builtBlocks: [ResidualConvBlock] = []
        var currentChannels = valid.stemChannels
        for stage in valid.stages {
            for blockIndex in 0 ..< stage.blockCount {
                let blockStride = blockIndex == 0 ? stage.stride : 1
                let block = try ResidualConvBlock(
                    inChannels: currentChannels,
                    outChannels: stage.channels,
                    stride: blockStride,
                    useBatchNorm: valid.useBatchNorm
                )
                builtBlocks.append(block)
                currentChannels = stage.channels
            }
        }
        self._blocks.wrappedValue = builtBlocks
        self._classifier.wrappedValue = Linear(currentChannels, valid.numClasses, bias: true)
        super.init()
    }

    public func featureMap(_ x: MLXArray) throws(BasaltError) -> MLXArray {
        try validateNHWCInput(
            x,
            expectedChannels: configuration.inChannels,
            context: "ConvNetImageClassifier"
        )
        var hidden = stemConv(x)
        if let stemNorm {
            hidden = stemNorm(hidden)
        }
        hidden = MLXNN.relu(hidden)
        for block in blocks {
            hidden = try block(hidden)
        }
        return hidden
    }

    public func callAsFunction(_ x: MLXArray) throws(BasaltError) -> MLXArray {
        let features = try featureMap(x)
        let pooled = features.mean(axes: [1, 2])
        return classifier(pooled)
    }

    public func probabilities(_ x: MLXArray) throws(BasaltError) -> MLXArray {
        let logits = try callAsFunction(x)
        return MLX.softmax(logits, axis: -1, precise: true)
    }

    public func classifyTopK(
        _ x: MLXArray,
        k: Int
    ) throws(BasaltError) -> [[(classIndex: Int, probability: Float)]] {
        guard k > 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "ConvNetImageClassifier.classifyTopK requires k > 0, got \(k)"
            )
        }
        let probs = try probabilities(x)
        eval(probs)
        let batch = probs.dim(0)
        let numClasses = configuration.numClasses
        let topCount = min(k, numClasses)
        let flat = probs.asType(.float32).asArray(Float.self)
        var ranked: [[(classIndex: Int, probability: Float)]] = []
        ranked.reserveCapacity(batch)
        for batchIndex in 0 ..< batch {
            let base = batchIndex * numClasses
            var entries: [(classIndex: Int, probability: Float)] = []
            entries.reserveCapacity(numClasses)
            for classIndex in 0 ..< numClasses {
                let probability = flat[base + classIndex]
                guard probability.isFinite else {
                    throw BasaltError.nonFiniteLogits
                }
                entries.append((classIndex: classIndex, probability: probability))
            }
            entries.sort { lhs, rhs in
                if lhs.probability != rhs.probability {
                    return lhs.probability > rhs.probability
                }
                return lhs.classIndex < rhs.classIndex
            }
            ranked.append(Array(entries.prefix(topCount)))
        }
        return ranked
    }
}
