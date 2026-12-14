import Foundation

public enum StockfishNNUEVersion: UInt32, Sendable, Equatable {
    case sfnnv9 = 0x7AF32F20
    case sfnnv10 = 0x7AF32F21
}

public struct StockfishNNUELayerDimensions: Sendable, Equatable {
    public let l1Dim: Int
    public let l2Dim: Int
    public let l3Dim: Int

    public init(l1Dim: Int, l2Dim: Int, l3Dim: Int) {
        self.l1Dim = l1Dim
        self.l2Dim = l2Dim
        self.l3Dim = l3Dim
    }
}

public struct StockfishNNUEFinalLayer: Sendable, Equatable {
    public let weights: [Int8]
    public let bias: Int32

    public init(weights: [Int8], bias: Int32) {
        self.weights = weights
        self.bias = bias
    }
}

public struct StockfishNNUELayerStack: Sendable, Equatable {
    public let fc0Weights: [Int8]
    public let fc0Biases: [Int32]
    public let fc1Weights: [Int8]
    public let fc1Biases: [Int32]
    public let fc2Weights: [Int8]
    public let fc2Bias: Int32
    public let l1Dim: Int
    public let l2Dim: Int
    public let l3Dim: Int

    public var fc0OutputCount: Int { fc0Biases.count }
    public var fc1Stride: Int { l3Dim > 0 ? (fc1Weights.count / l3Dim) : l2Dim }

    public init(
        dimensions: StockfishNNUELayerDimensions,
        fc0Weights: [Int8],
        fc0Biases: [Int32],
        fc1Weights: [Int8],
        fc1Biases: [Int32],
        fc2: StockfishNNUEFinalLayer
    ) throws(NativeChessModelError) {
        let l1 = dimensions.l1Dim
        let l2 = dimensions.l2Dim
        let l3 = dimensions.l3Dim
        guard l1 >= 16, l1 % 16 == 0, l2 >= 1, l3 >= 1 else {
            throw .invalidTensor("Invalid Stockfish stack dimensions \(l1)-\(l2)-\(l3)")
        }
        guard fc0Biases.count == l2 || fc0Biases.count == l2 + 1,
              fc0Weights.count == fc0Biases.count * l1 else {
            throw .invalidTensor("Invalid FC0 tensor sizes for \(l1)->\(l2)")
        }
        guard fc1Biases.count == l3,
              fc1Weights.count % l3 == 0,
              fc1Weights.count / l3 >= l2 else {
            throw .invalidTensor("Invalid FC1 tensor sizes for \(l2)->\(l3)")
        }
        guard fc2.weights.count == l3 else {
            throw .invalidTensor("Invalid FC2 weights length \(fc2.weights.count), expected \(l3)")
        }
        self.fc0Weights = fc0Weights
        self.fc0Biases = fc0Biases
        self.fc1Weights = fc1Weights
        self.fc1Biases = fc1Biases
        self.fc2Weights = fc2.weights
        self.fc2Bias = fc2.bias
        self.l1Dim = l1
        self.l2Dim = l2
        self.l3Dim = l3
    }
}

public struct StockfishNNUEDimensions: Sendable, Equatable {
    public let ftDim: Int
    public let l2Dim: Int
    public let l3Dim: Int
    public let psqtBuckets: Int
    public let layerStacks: Int

    public init(
        ftDim: Int = 3072,
        l2Dim: Int = 15,
        l3Dim: Int = 32,
        psqtBuckets: Int = 8,
        layerStacks: Int = 8
    ) {
        self.ftDim = ftDim
        self.l2Dim = l2Dim
        self.l3Dim = l3Dim
        self.psqtBuckets = psqtBuckets
        self.layerStacks = layerStacks
    }
}

public struct StockfishNNUEArchitecture: Sendable, Equatable {
    public let version: StockfishNNUEVersion
    public let architectureHash: UInt32
    public let description: String
    public let ftDim: Int
    public let l2Dim: Int
    public let l3Dim: Int
    public let psqtBuckets: Int
    public let layerStacks: Int
    public let smallNetThreshold: Int32?

    public var dimensions: StockfishNNUEDimensions {
        StockfishNNUEDimensions(
            ftDim: ftDim, l2Dim: l2Dim, l3Dim: l3Dim,
            psqtBuckets: psqtBuckets, layerStacks: layerStacks
        )
    }

    public init(
        version: StockfishNNUEVersion = .sfnnv9,
        description: String = "basalt-sfnn",
        dimensions: StockfishNNUEDimensions,
        smallNetThreshold: Int32? = nil,
        architectureHash: UInt32? = nil
    ) {
        self.version = version
        self.description = description
        self.ftDim = dimensions.ftDim
        self.l2Dim = dimensions.l2Dim
        self.l3Dim = dimensions.l3Dim
        self.psqtBuckets = dimensions.psqtBuckets
        self.layerStacks = dimensions.layerStacks
        self.smallNetThreshold = smallNetThreshold
        self.architectureHash = architectureHash ?? Self.computeHash(
            version: version, dimensions: dimensions, smallNetThreshold: smallNetThreshold
        )
    }

    public static func computeHash(
        version: StockfishNNUEVersion,
        dimensions: StockfishNNUEDimensions,
        smallNetThreshold: Int32?
    ) -> UInt32 {
        var h: UInt32 = 0x811C_9DC5
        let parts: [UInt32] = [
            version.rawValue,
            UInt32(bitPattern: Int32(dimensions.ftDim)),
            UInt32(bitPattern: Int32(dimensions.l2Dim)),
            UInt32(bitPattern: Int32(dimensions.l3Dim)),
            UInt32(bitPattern: Int32(dimensions.psqtBuckets)),
            UInt32(bitPattern: Int32(dimensions.layerStacks)),
            smallNetThreshold.map { UInt32(bitPattern: $0) ^ 0xA5A5_5A5A } ?? 0x1357_2468,
        ]
        for part in parts {
            h ^= part
            h = h &* 0x0100_0193
        }
        return h
    }
}

public struct StockfishNNUETransformerAndStacks: Sendable, Equatable {
    public let ftDim: Int
    public let psqtBuckets: Int
    public let ftBiases: [Int16]
    public let ftWeights: [Int16]
    public let ftPsqtWeights: [Int32]
    public let stacks: [StockfishNNUELayerStack]

    public init(
        ftDim: Int,
        psqtBuckets: Int,
        ftBiases: [Int16],
        ftWeights: [Int16],
        ftPsqtWeights: [Int32],
        stacks: [StockfishNNUELayerStack]
    ) throws(NativeChessModelError) {
        guard ftDim >= 16, ftDim <= 8192, ftDim % 16 == 0 else {
            throw .invalidTensor("Invalid Stockfish ftDim \(ftDim)")
        }
        guard psqtBuckets >= 1, psqtBuckets <= 16 else {
            throw .invalidTensor("Invalid Stockfish psqtBuckets \(psqtBuckets)")
        }
        guard ftBiases.count == ftDim,
              ftWeights.count == StockfishNNUEWeights.halfKAFeatureCount * ftDim,
              ftPsqtWeights.count == StockfishNNUEWeights.halfKAFeatureCount * psqtBuckets,
              !stacks.isEmpty,
              stacks.allSatisfy({ $0.l1Dim == ftDim }) else {
            throw .invalidTensor("Stockfish transformer tensor shape mismatch")
        }
        self.ftDim = ftDim
        self.psqtBuckets = psqtBuckets
        self.ftBiases = ftBiases
        self.ftWeights = ftWeights
        self.ftPsqtWeights = ftPsqtWeights
        self.stacks = stacks
    }
}

public struct StockfishNNUEWeights: Sendable, Equatable {
    public static let halfKAFeatureCount = 22_528

    public let architecture: StockfishNNUEArchitecture
    public let primary: StockfishNNUETransformerAndStacks
    public let smallNet: StockfishNNUETransformerAndStacks?

    public var ftDim: Int { primary.ftDim }
    public var ftBiases: [Int16] { primary.ftBiases }
    public var ftWeights: [Int16] { primary.ftWeights }
    public var ftPsqtWeights: [Int32] { primary.ftPsqtWeights }
    public var stacks: [StockfishNNUELayerStack] { primary.stacks }

    public init(
        architecture: StockfishNNUEArchitecture,
        primary: StockfishNNUETransformerAndStacks,
        smallNet: StockfishNNUETransformerAndStacks? = nil
    ) throws(NativeChessModelError) {
        guard primary.ftDim == architecture.ftDim,
              primary.psqtBuckets == architecture.psqtBuckets,
              primary.stacks.count == architecture.layerStacks else {
            throw .invalidTensor("Primary transformer does not match Stockfish architecture")
        }
        self.architecture = architecture
        self.primary = primary
        self.smallNet = smallNet
    }
}
