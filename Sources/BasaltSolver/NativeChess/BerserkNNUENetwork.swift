import BasaltEnvs
import Foundation

public struct BerserkNNUENetwork: Sendable, Equatable, NativeChessLeafEvaluator {
    public static let magic = "BRSK"
    public static let kingBuckets = 16
    public static let featureCount = 12_288

    let core: KingBucketNNUECore

    public var family: NativeChessModelFamily { .berserkNN }
    public var version: UInt32 { core.config.version }
    public var hiddenSize: Int { core.config.hiddenSize }
    public var outputBuckets: Int { core.config.outputBuckets }
    public var quantization: KingBucketNNUEQuantization { core.quantization }
    public var weights: KingBucketNNUEWeights { core.weights }

    public init(
        version: UInt32 = 1,
        hiddenSize: Int,
        outputBuckets: Int = 8,
        quantization: KingBucketNNUEQuantization = KingBucketNNUEQuantization(),
        weights: KingBucketNNUEWeights
    ) throws(NativeChessModelError) {
        let config = KingBucketNNUEConfig(
            magic: Self.magic, version: version, hiddenSize: hiddenSize,
            kingBuckets: Self.kingBuckets, outputBuckets: outputBuckets, activation: .screlu
        )
        self.core = try KingBucketNNUECore(config: config, quantization: quantization, weights: weights)
    }

    init(core: KingBucketNNUECore) {
        self.core = core
    }

    public static func load(from url: URL) throws(NativeChessModelError) -> BerserkNNUENetwork {
        try load(fromData: try NativeChessFormatDetector.readFileData(at: url))
    }

    public static func load(fromData data: Data) throws(NativeChessModelError) -> BerserkNNUENetwork {
        let core = try KingBucketNNUECore.load(
            fromData: data, expectedMagic: Self.magic,
            defaultKingBuckets: Self.kingBuckets, includeKingBuckets: false, activation: .screlu
        )
        return BerserkNNUENetwork(core: core)
    }

    public func encodeBinary() -> Data {
        core.encodeBinary(includeKingBuckets: false)
    }

    public func evaluateCentipawns(position: Chess) -> Int32 {
        core.evaluateCentipawns(position: position)
    }

    public func evaluateScalarReference(position: Chess) -> Int32 {
        core.evaluateScalarReference(position: position)
    }
}

public struct BerserkNNUEAccumulator: Sendable, Equatable {
    private var core = KingBucketNNUEAccumulatorCore()

    public init() {}

    public mutating func reset(position: Chess, network: BerserkNNUENetwork) {
        core.reset(position: position, core: network.core)
    }

    public mutating func applyDelta(before: Chess, move: ChessMove, network: BerserkNNUENetwork) {
        core.applyDelta(before: before, move: move, core: network.core)
    }

    public func evaluateCentipawns(position: Chess, network: BerserkNNUENetwork) -> Int32 {
        core.evaluateCentipawns(position: position, core: network.core)
    }
}
