import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

struct GeometryCase: Sendable {
    let inH: Int
    let inW: Int
    let kernel: Int
    let stride: Int
    let padding: Int
    let expectedH: Int
    let expectedW: Int
}

struct Conv2dParityCase: Sendable {
    let stride: Int
    let padding: Int
    let bias: Bool
}

struct ResidualParityCase: Sendable {
    let inChannels: Int
    let outChannels: Int
    let stride: Int
}

@Suite("Convolutional image classifier and residual block parity (#816)", .serialized)
struct ConvNetClassifierTests {
    private static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        guard lhs.count == rhs.count, !lhs.isEmpty else { return .infinity }
        return zip(lhs, rhs).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
    }

    private static func kernelParams(from conv: Conv2d) -> Conv2dKernelParams {
        Conv2dKernelParams(
            weight: conv.weight.asType(.float32).asArray(Float.self),
            bias: conv.bias?.asType(.float32).asArray(Float.self),
            outChannels: conv.weight.dim(0),
            kernelSize: conv.weight.dim(1),
            stride: conv.stride.0,
            padding: conv.padding.0
        )
    }

    private static func referenceReLU(_ values: [Float]) -> [Float] {
        values.map { $0 > 0 ? $0 : 0 }
    }

    @Test(
        "ConvOutputGeometry computes exact 2D floor formula across strides, kernels, and padding",
        arguments: [
            GeometryCase(inH: 8, inW: 8, kernel: 3, stride: 1, padding: 1, expectedH: 8, expectedW: 8),
            GeometryCase(inH: 8, inW: 8, kernel: 3, stride: 2, padding: 1, expectedH: 4, expectedW: 4),
            GeometryCase(inH: 7, inW: 9, kernel: 3, stride: 2, padding: 1, expectedH: 4, expectedW: 5),
            GeometryCase(inH: 10, inW: 6, kernel: 3, stride: 2, padding: 0, expectedH: 4, expectedW: 2),
            GeometryCase(inH: 5, inW: 5, kernel: 5, stride: 1, padding: 0, expectedH: 1, expectedW: 1),
            GeometryCase(inH: 9, inW: 7, kernel: 1, stride: 2, padding: 0, expectedH: 5, expectedW: 4),
        ]
    )
    func outputGeometryFormula(_ spec: GeometryCase) throws {
        let geometry = try ConvOutputGeometry.compute(
            inputHeight: spec.inH,
            inputWidth: spec.inW,
            kernelSize: spec.kernel,
            stride: spec.stride,
            padding: spec.padding
        )
        #expect(geometry == ConvOutputGeometry(height: spec.expectedH, width: spec.expectedW))
    }

    @Test("Invalid configurations, geometries, reference tensors, and NHWC inputs are rejected with BasaltError")
    func invalidConfigsAndInputsRefused() throws {
        let validConfig = try ConvNetConfiguration(
            inChannels: 3,
            numClasses: 5,
            stemChannels: 8,
            stages: [
                ConvStageSpec(channels: 8, blockCount: 1, stride: 1),
                ConvStageSpec(channels: 16, blockCount: 2, stride: 2),
            ],
            useBatchNorm: true
        ).validated()
        let encoded = try JSONEncoder().encode(validConfig)
        let decoded = try JSONDecoder().decode(ConvNetConfiguration.self, from: encoded)
        #expect(decoded == validConfig)

        let badConfigs = [
            ConvNetConfiguration(inChannels: 0, numClasses: 4, stemChannels: 8, stages: [ConvStageSpec(channels: 8, blockCount: 1)]),
            ConvNetConfiguration(inChannels: 3, numClasses: 0, stemChannels: 8, stages: [ConvStageSpec(channels: 8, blockCount: 1)]),
            ConvNetConfiguration(inChannels: 3, numClasses: 4, stemChannels: 0, stages: [ConvStageSpec(channels: 8, blockCount: 1)]),
            ConvNetConfiguration(inChannels: 3, numClasses: 4, stemChannels: 8, stages: []),
            ConvNetConfiguration(inChannels: 3, numClasses: 4, stemChannels: 8, stages: [ConvStageSpec(channels: 0, blockCount: 1)]),
            ConvNetConfiguration(inChannels: 3, numClasses: 4, stemChannels: 8, stages: [ConvStageSpec(channels: 8, blockCount: 0)]),
            ConvNetConfiguration(inChannels: 3, numClasses: 4, stemChannels: 8, stages: [ConvStageSpec(channels: 8, blockCount: 1, stride: 0)]),
        ]
        for bad in badConfigs {
            #expect(throws: BasaltError.self) { _ = try bad.validated() }
            #expect(throws: BasaltError.self) { _ = try ConvNetImageClassifier(configuration: bad) }
        }

        #expect(throws: BasaltError.self) { _ = try ConvOutputGeometry.compute(inputHeight: 0, inputWidth: 4, kernelSize: 3) }
        #expect(throws: BasaltError.self) { _ = try ConvOutputGeometry.compute(inputHeight: 2, inputWidth: 2, kernelSize: 3, stride: 1, padding: 0) }
        #expect(throws: BasaltError.self) { _ = try ConvOutputGeometry.compute(inputHeight: 4, inputWidth: 4, kernelSize: 3, stride: 0, padding: 1) }
        #expect(throws: BasaltError.self) { _ = try ConvOutputGeometry.compute(inputHeight: 4, inputWidth: 4, kernelSize: 3, stride: 1, padding: -1) }
        #expect(throws: BasaltError.self) { _ = try ResidualConvBlock(inChannels: 0, outChannels: 4, stride: 1) }

        let badTensor = NHWCTensor(values: [1, 2], batch: 1, height: 2, width: 2, channels: 1)
        let badKernel = Conv2dKernelParams(weight: [], outChannels: 1, kernelSize: 3)
        #expect(throws: BasaltError.self) { _ = try ConvNetReference.referenceConv2dNHWC(input: badTensor, kernel: badKernel) }
        #expect(throws: BasaltError.self) { _ = try ConvNetReference.referenceGlobalAvgPoolNHWC(input: badTensor) }

        let model = try ConvNetImageClassifier(configuration: validConfig)
        model.train(false)
        #expect(throws: BasaltError.self) { _ = try model(MLXArray.zeros([2, 8, 8])) }
        #expect(throws: BasaltError.self) { _ = try model(MLXArray.zeros([2, 8, 8, 4])) }
        #expect(throws: BasaltError.self) { _ = try model(MLXArray.zeros([2, 0, 8, 3])) }
        #expect(throws: BasaltError.self) { _ = try model.classifyTopK(MLXArray.zeros([1, 8, 8, 3]), k: 0) }
    }

    @Test(
        "MLX Conv2d matches Double CPU referenceConv2dNHWC across strides, padding, and bias",
        arguments: [
            Conv2dParityCase(stride: 1, padding: 0, bias: true),
            Conv2dParityCase(stride: 1, padding: 1, bias: false),
            Conv2dParityCase(stride: 2, padding: 1, bias: true),
            Conv2dParityCase(stride: 2, padding: 0, bias: false),
        ]
    )
    func conv2dMatchesCPUReference(_ spec: Conv2dParityCase) throws {
        let (batch, height, width, inC, outC) = (2, 7, 6, 3, 5)
        let seed = UInt64(81600 + spec.stride * 10 + spec.padding * 2 + (spec.bias ? 1 : 0))
        let (conv, input) = withRandomState(MLXRandom.RandomState(seed: seed)) {
            let layer = Conv2d(
                inputChannels: inC,
                outputChannels: outC,
                kernelSize: 3,
                stride: IntOrPair(spec.stride),
                padding: IntOrPair(spec.padding),
                bias: spec.bias
            )
            let x = MLXRandom.normal([batch, height, width, inC])
            eval(layer, x)
            return (layer, x)
        }
        let mlxOut = conv(input)
        eval(mlxOut)

        let nhwcIn = NHWCTensor(
            values: input.asType(.float32).asArray(Float.self),
            batch: batch,
            height: height,
            width: width,
            channels: inC
        )
        let refOut = try ConvNetReference.referenceConv2dNHWC(
            input: nhwcIn,
            kernel: Self.kernelParams(from: conv)
        )
        #expect(mlxOut.shape == [batch, refOut.height, refOut.width, outC])
        #expect(Self.maxAbsDiff(mlxOut.asType(.float32).asArray(Float.self), refOut.values) < 1e-4)
    }
}

extension ConvNetClassifierTests {
    @Test(
        "ResidualConvBlock and global average pooling match Double CPU reference with identity and projection shortcuts",
        arguments: [
            ResidualParityCase(inChannels: 4, outChannels: 4, stride: 1),
            ResidualParityCase(inChannels: 4, outChannels: 6, stride: 1),
            ResidualParityCase(inChannels: 4, outChannels: 8, stride: 2),
        ]
    )
    func residualBlockAndGlobalAvgPoolParity(_ spec: ResidualParityCase) throws {
        let (batch, height, width) = (2, 7, 6)
        let seed = UInt64(81700 + spec.inChannels * 10 + spec.outChannels * 3 + spec.stride)
        let (block, input) = try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let unit = try ResidualConvBlock(
                inChannels: spec.inChannels,
                outChannels: spec.outChannels,
                stride: spec.stride,
                useBatchNorm: false
            )
            unit.train(false)
            let x = MLXRandom.normal([batch, height, width, spec.inChannels])
            eval(unit, x)
            return (unit, x)
        }
        let mlxOut = try block(input)
        let mlxPooled = mlxOut.mean(axes: [1, 2])
        eval(mlxOut, mlxPooled)

        let nhwcIn = NHWCTensor(
            values: input.asType(.float32).asArray(Float.self),
            batch: batch,
            height: height,
            width: width,
            channels: spec.inChannels
        )
        let c1 = try ConvNetReference.referenceConv2dNHWC(input: nhwcIn, kernel: Self.kernelParams(from: block.conv1))
        let r1 = NHWCTensor(
            values: Self.referenceReLU(c1.values),
            batch: c1.batch,
            height: c1.height,
            width: c1.width,
            channels: c1.channels
        )
        let c2 = try ConvNetReference.referenceConv2dNHWC(input: r1, kernel: Self.kernelParams(from: block.conv2))
        let skip: NHWCTensor
        if let shortcutConv = block.shortcutConv {
            skip = try ConvNetReference.referenceConv2dNHWC(input: nhwcIn, kernel: Self.kernelParams(from: shortcutConv))
        } else {
            skip = nhwcIn
        }
        #expect(c2.height == skip.height)
        #expect(c2.width == skip.width)
        #expect(c2.channels == skip.channels)

        let combined = Self.referenceReLU(zip(c2.values, skip.values).map { Float(Double($0) + Double($1)) })
        let refBlockOut = NHWCTensor(
            values: combined,
            batch: c2.batch,
            height: c2.height,
            width: c2.width,
            channels: c2.channels
        )
        let refPooled = try ConvNetReference.referenceGlobalAvgPoolNHWC(input: refBlockOut)

        #expect(mlxOut.shape == [batch, refBlockOut.height, refBlockOut.width, spec.outChannels])
        #expect(mlxPooled.shape == [batch, spec.outChannels])
        #expect(Self.maxAbsDiff(mlxOut.asType(.float32).asArray(Float.self), refBlockOut.values) < 1e-4)
        #expect(Self.maxAbsDiff(mlxPooled.asType(.float32).asArray(Float.self), refPooled) < 1e-4)
    }

    @Test("Multi-stage ConvNetImageClassifier downsampling shapes match ConvOutputGeometry with and without BatchNorm", arguments: [true, false])
    func multiStageDownsamplingAndShapes(useBatchNorm: Bool) throws {
        let config = try ConvNetConfiguration(
            inChannels: 3,
            numClasses: 7,
            stemChannels: 6,
            stages: [
                ConvStageSpec(channels: 6, blockCount: 2, stride: 1),
                ConvStageSpec(channels: 12, blockCount: 2, stride: 2),
                ConvStageSpec(channels: 16, blockCount: 1, stride: 2),
            ],
            useBatchNorm: useBatchNorm
        ).validated()
        let (batch, height, width) = (2, 15, 13)
        let expectedGeo = try config.outputGeometry(inputHeight: height, inputWidth: width)
        #expect(expectedGeo == ConvOutputGeometry(height: 4, width: 4))

        let (model, input) = try withRandomState(MLXRandom.RandomState(seed: useBatchNorm ? 8181 : 8182)) {
            let net = try ConvNetImageClassifier(configuration: config)
            net.train(false)
            let x = MLXRandom.normal([batch, height, width, config.inChannels])
            eval(net, x)
            return (net, x)
        }
        let features = try model.featureMap(input)
        let logits = try model(input)
        eval(features, logits)

        #expect(features.shape == [batch, expectedGeo.height, expectedGeo.width, 16])
        #expect(logits.shape == [batch, config.numClasses])
        let flatLogits = logits.asType(.float32).asArray(Float.self)
        let allFinite = flatLogits.allSatisfy { $0.isFinite }
        #expect(allFinite)
    }
}

extension ConvNetClassifierTests {
    @Test("ConvNetImageClassifier eval mode is deterministic and classifyTopK returns a valid sorted probability simplex")
    func evalDeterminismAndProbabilitySimplex() throws {
        let config = try ConvNetConfiguration(
            inChannels: 3,
            numClasses: 5,
            stemChannels: 8,
            stages: [
                ConvStageSpec(channels: 8, blockCount: 1, stride: 1),
                ConvStageSpec(channels: 12, blockCount: 1, stride: 2),
            ],
            useBatchNorm: true
        ).validated()
        let (model, input) = try withRandomState(MLXRandom.RandomState(seed: 8190)) {
            let net = try ConvNetImageClassifier(configuration: config)
            net.train(false)
            let x = MLXRandom.normal([3, 12, 12, 3]) + MLXArray(Float(2.5))
            eval(net, x)
            return (net, x)
        }

        let firstLogits = try model(input)
        let secondLogits = try model(input)
        let singleLogits = try model(input[0 ..< 1])
        let probs = try model.probabilities(input)
        eval(firstLogits, secondLogits, singleLogits, probs)

        let firstFlat = firstLogits.asType(.float32).asArray(Float.self)
        let secondFlat = secondLogits.asType(.float32).asArray(Float.self)
        let singleFlat = singleLogits.asType(.float32).asArray(Float.self)
        #expect(Self.maxAbsDiff(firstFlat, secondFlat) < 1e-6)
        #expect(Self.maxAbsDiff(Array(firstFlat[0 ..< 5]), singleFlat) < 1e-5)

        let probValues = probs.asType(.float32).asArray(Float.self)
        let allFinite = probValues.allSatisfy { $0.isFinite }
        #expect(allFinite)
        for batchIndex in 0 ..< 3 {
            let row = Array(probValues[(batchIndex * 5) ..< ((batchIndex + 1) * 5)])
            let rowSum = row.reduce(Float(0), +)
            #expect(abs(rowSum - 1.0) < 1e-5)
            for value in row {
                #expect(value >= 0 && value <= 1)
            }
        }

        let top3 = try model.classifyTopK(input, k: 3)
        let topAll = try model.classifyTopK(input, k: 10)
        #expect(top3.count == 3)
        #expect(topAll.count == 3)
        for batchIndex in 0 ..< 3 {
            let items = top3[batchIndex]
            #expect(items.count == 3)
            #expect(topAll[batchIndex].count == config.numClasses)
            #expect(items[0].probability >= items[1].probability)
            #expect(items[1].probability >= items[2].probability)
            let totalFromTopAll = topAll[batchIndex].reduce(Float(0)) { $0 + $1.probability }
            #expect(abs(totalFromTopAll - 1.0) < 1e-5)
            let indices = Set(topAll[batchIndex].map(\.classIndex))
            #expect(indices == Set(0 ..< config.numClasses))
        }

        let nanInput = MLXArray.full([1, 12, 12, 3], values: MLXArray(Float.nan, dtype: .float32))
        #expect(throws: BasaltError.self) {
            _ = try model.classifyTopK(nanInput, k: 2)
        }

        #expect(throws: BasaltError.self) {
            _ = try ConvOutputGeometry.compute(inputHeight: Int.max, inputWidth: 4, kernelSize: 1, stride: 1, padding: 1)
        }
        #expect(throws: BasaltError.self) {
            _ = try ConvOutputGeometry.compute(inputHeight: 4, inputWidth: Int.max, kernelSize: 1, stride: 1, padding: 1)
        }
        let overflowTensor = NHWCTensor(values: [], batch: Int.max, height: 2, width: 1, channels: 1)
        #expect(!overflowTensor.isValid)
        let smallValid = NHWCTensor(values: [1.0], batch: 1, height: 1, width: 1, channels: 1)
        let overflowKernel = Conv2dKernelParams(weight: [], outChannels: Int.max, kernelSize: 3)
        #expect(throws: BasaltError.self) {
            _ = try ConvNetReference.referenceConv2dNHWC(input: smallValid, kernel: overflowKernel)
        }
        let hugePadKernel = Conv2dKernelParams(weight: [1.0], outChannels: 1, kernelSize: 1, stride: 1, padding: 2_147_483_648)
        #expect(throws: BasaltError.self) {
            _ = try ConvNetReference.referenceConv2dNHWC(input: smallValid, kernel: hugePadKernel)
        }
    }
}
