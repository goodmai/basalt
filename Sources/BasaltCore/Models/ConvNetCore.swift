import Foundation

public struct ConvStageSpec: Sendable, Codable, Equatable {
    public let channels: Int
    public let blockCount: Int
    public let stride: Int

    public init(channels: Int, blockCount: Int, stride: Int = 1) {
        self.channels = channels
        self.blockCount = blockCount
        self.stride = stride
    }

    public func validated(stageIndex: Int = 0) throws(BasaltError) -> ConvStageSpec {
        let path = "convnet.stage[\(stageIndex)]"
        guard channels > 0 else {
            throw BasaltError.modelConfigurationInvalid(
                path: path,
                reason: "channels must be positive, got \(channels)"
            )
        }
        guard blockCount > 0 else {
            throw BasaltError.modelConfigurationInvalid(
                path: path,
                reason: "blockCount must be positive, got \(blockCount)"
            )
        }
        guard stride > 0 else {
            throw BasaltError.modelConfigurationInvalid(
                path: path,
                reason: "stride must be positive, got \(stride)"
            )
        }
        return self
    }
}

public struct ConvOutputGeometry: Sendable, Codable, Equatable {
    public let height: Int
    public let width: Int

    public init(height: Int, width: Int) {
        self.height = height
        self.width = width
    }

    public static func compute(
        inputHeight: Int,
        inputWidth: Int,
        kernelSize: Int,
        stride: Int = 1,
        padding: Int = 0
    ) throws(BasaltError) -> ConvOutputGeometry {
        let outHeight = try computeAxis(
            input: inputHeight,
            kernel: kernelSize,
            stride: stride,
            padding: padding,
            axisName: "height"
        )
        let outWidth = try computeAxis(
            input: inputWidth,
            kernel: kernelSize,
            stride: stride,
            padding: padding,
            axisName: "width"
        )
        return ConvOutputGeometry(height: outHeight, width: outWidth)
    }

    private static func computeAxis(
        input: Int,
        kernel: Int,
        stride: Int,
        padding: Int,
        axisName: String
    ) throws(BasaltError) -> Int {
        guard input > 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "convnet \(axisName) must be positive, got \(input)"
            )
        }
        guard kernel > 0, stride > 0, padding >= 0 else {
            throw BasaltError.modelConfigurationInvalid(
                path: "convnet.geometry",
                reason: "kernel (\(kernel)) and stride (\(stride)) must be > 0 and padding (\(padding)) must be >= 0"
            )
        }
        guard padding <= (Int.max - input) / 2 else {
            throw BasaltError.invalidRequestStructure(
                details: "convnet padded \(axisName) overflow for input \(input) and padding \(padding)"
            )
        }
        let padded = input + 2 * padding
        guard padded >= kernel else {
            throw BasaltError.invalidRequestStructure(
                details: "convnet padded \(axisName) \(padded) is smaller than kernel size \(kernel)"
            )
        }
        return (padded - kernel) / stride + 1
    }
}

public struct ConvNetConfiguration: Sendable, Codable, Equatable {
    public let inChannels: Int
    public let numClasses: Int
    public let stemChannels: Int
    public let stages: [ConvStageSpec]
    public let useBatchNorm: Bool

    public init(
        inChannels: Int,
        numClasses: Int,
        stemChannels: Int = 16,
        stages: [ConvStageSpec],
        useBatchNorm: Bool = true
    ) {
        self.inChannels = inChannels
        self.numClasses = numClasses
        self.stemChannels = stemChannels
        self.stages = stages
        self.useBatchNorm = useBatchNorm
    }

    public var finalChannels: Int {
        stages.last?.channels ?? stemChannels
    }

    public func validated() throws(BasaltError) -> ConvNetConfiguration {
        guard inChannels > 0 else {
            throw BasaltError.modelConfigurationInvalid(
                path: "convnet",
                reason: "inChannels must be positive, got \(inChannels)"
            )
        }
        guard numClasses > 0 else {
            throw BasaltError.modelConfigurationInvalid(
                path: "convnet",
                reason: "numClasses must be positive, got \(numClasses)"
            )
        }
        guard stemChannels > 0 else {
            throw BasaltError.modelConfigurationInvalid(
                path: "convnet",
                reason: "stemChannels must be positive, got \(stemChannels)"
            )
        }
        guard !stages.isEmpty else {
            throw BasaltError.modelConfigurationInvalid(
                path: "convnet",
                reason: "stages must contain at least one ConvStageSpec"
            )
        }
        for (index, stage) in stages.enumerated() {
            _ = try stage.validated(stageIndex: index)
        }
        return self
    }

    public func outputGeometry(
        inputHeight: Int,
        inputWidth: Int
    ) throws(BasaltError) -> ConvOutputGeometry {
        _ = try validated()
        var current = try ConvOutputGeometry.compute(
            inputHeight: inputHeight,
            inputWidth: inputWidth,
            kernelSize: 3,
            stride: 1,
            padding: 1
        )
        for stage in stages {
            current = try ConvOutputGeometry.compute(
                inputHeight: current.height,
                inputWidth: current.width,
                kernelSize: 3,
                stride: stage.stride,
                padding: 1
            )
        }
        return current
    }
}

public struct NHWCTensor: Sendable, Equatable {
    public let values: [Float]
    public let batch: Int
    public let height: Int
    public let width: Int
    public let channels: Int

    public init(values: [Float], batch: Int, height: Int, width: Int, channels: Int) {
        self.values = values
        self.batch = batch
        self.height = height
        self.width = width
        self.channels = channels
    }

    public var isValid: Bool {
        guard batch > 0, height > 0, width > 0, channels > 0 else {
            return false
        }
        let (bh, o1) = batch.multipliedReportingOverflow(by: height)
        let (bhw, o2) = bh.multipliedReportingOverflow(by: width)
        let (total, o3) = bhw.multipliedReportingOverflow(by: channels)
        return !o1 && !o2 && !o3 && values.count == total
    }
}

public struct Conv2dKernelParams: Sendable, Equatable {
    public let weight: [Float]
    public let bias: [Float]?
    public let outChannels: Int
    public let kernelSize: Int
    public let stride: Int
    public let padding: Int

    public init(
        weight: [Float],
        bias: [Float]? = nil,
        outChannels: Int,
        kernelSize: Int,
        stride: Int = 1,
        padding: Int = 0
    ) {
        self.weight = weight
        self.bias = bias
        self.outChannels = outChannels
        self.kernelSize = kernelSize
        self.stride = stride
        self.padding = padding
    }
}

public enum ConvNetReference: Sendable {
    public static let maxReferenceOutputElements: Int = 16_777_216

    public static func referenceConv2dNHWC(
        input: NHWCTensor,
        kernel: Conv2dKernelParams
    ) throws(BasaltError) -> NHWCTensor {
        guard input.isValid else {
            throw BasaltError.invalidRequestStructure(
                details: "convnet reference NHWC input tensor has invalid shape or element count"
            )
        }
        guard
            kernel.outChannels > 0,
            kernel.kernelSize > 0,
            let expectedWeights = checkedProduct([kernel.outChannels, kernel.kernelSize, kernel.kernelSize, input.channels]),
            kernel.weight.count == expectedWeights,
            kernel.bias == nil || kernel.bias?.count == kernel.outChannels
        else {
            throw BasaltError.invalidRequestStructure(
                details: "convnet reference kernel weights or bias do not match NHWC tensor channels"
            )
        }
        let geometry = try ConvOutputGeometry.compute(
            inputHeight: input.height,
            inputWidth: input.width,
            kernelSize: kernel.kernelSize,
            stride: kernel.stride,
            padding: kernel.padding
        )
        guard
            let outputElements = checkedProduct([input.batch, geometry.height, geometry.width, kernel.outChannels]),
            outputElements <= maxReferenceOutputElements
        else {
            throw BasaltError.invalidRequestStructure(
                details: "convnet reference output element count exceeds budget (\(maxReferenceOutputElements))"
            )
        }
        var out: [Float] = []
        out.reserveCapacity(outputElements)
        for batchIndex in 0 ..< input.batch {
            for outRow in 0 ..< geometry.height {
                for outCol in 0 ..< geometry.width {
                    out.append(contentsOf: computePixelChannels(
                        input: input,
                        kernel: kernel,
                        batch: batchIndex,
                        outRow: outRow,
                        outCol: outCol
                    ))
                }
            }
        }
        return NHWCTensor(
            values: out,
            batch: input.batch,
            height: geometry.height,
            width: geometry.width,
            channels: kernel.outChannels
        )
    }

    private static func checkedProduct(_ factors: [Int]) -> Int? {
        var acc = 1
        for factor in factors {
            guard factor > 0 else { return nil }
            let (next, overflow) = acc.multipliedReportingOverflow(by: factor)
            guard !overflow else { return nil }
            acc = next
        }
        return acc
    }

    public static func referenceGlobalAvgPoolNHWC(
        input: NHWCTensor
    ) throws(BasaltError) -> [Float] {
        guard input.isValid else {
            throw BasaltError.invalidRequestStructure(
                details: "convnet reference global average pool input tensor is invalid"
            )
        }
        let spatialArea = Double(input.height * input.width)
        var output = [Float](repeating: 0, count: input.batch * input.channels)
        for batchIndex in 0 ..< input.batch {
            var sums = [Double](repeating: 0, count: input.channels)
            for row in 0 ..< input.height {
                for col in 0 ..< input.width {
                    let base = ((batchIndex * input.height + row) * input.width + col) * input.channels
                    for ch in 0 ..< input.channels {
                        sums[ch] += Double(input.values[base + ch])
                    }
                }
            }
            let outBase = batchIndex * input.channels
            for ch in 0 ..< input.channels {
                output[outBase + ch] = Float(sums[ch] / spatialArea)
            }
        }
        return output
    }

    private static func computePixelChannels(
        input: NHWCTensor,
        kernel: Conv2dKernelParams,
        batch: Int,
        outRow: Int,
        outCol: Int
    ) -> [Float] {
        let kSize = kernel.kernelSize
        let inC = input.channels
        var acc = (0 ..< kernel.outChannels).map { oc in Double(kernel.bias?[oc] ?? 0) }
        for kh in 0 ..< kSize {
            let inRow = outRow * kernel.stride + kh - kernel.padding
            guard (0 ..< input.height).contains(inRow) else { continue }
            for kw in 0 ..< kSize {
                let inCol = outCol * kernel.stride + kw - kernel.padding
                guard (0 ..< input.width).contains(inCol) else { continue }
                let inBase = ((batch * input.height + inRow) * input.width + inCol) * inC
                for oc in 0 ..< kernel.outChannels {
                    let wBase = ((oc * kSize + kh) * kSize + kw) * inC
                    for ic in 0 ..< inC {
                        acc[oc] += Double(input.values[inBase + ic]) * Double(kernel.weight[wBase + ic])
                    }
                }
            }
        }
        return acc.map { Float($0) }
    }
}
