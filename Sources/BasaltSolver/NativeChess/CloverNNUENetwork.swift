import BasaltEnvs
import Foundation

public struct CloverNNUENetwork: Sendable, Equatable, NativeChessLeafEvaluator {
    public static let magic = "CLVR"
    public static let defaultKingBuckets = 16

    let core: KingBucketNNUECore

    public var family: NativeChessModelFamily { .cloverNNUE }
    public var version: UInt32 { core.config.version }
    public var hiddenSize: Int { core.config.hiddenSize }
    public var kingBuckets: Int { core.config.kingBuckets }
    public var outputBuckets: Int { core.config.outputBuckets }
    public var featureCount: Int { core.config.featureCount }
    public var quantization: KingBucketNNUEQuantization { core.quantization }
    public var weights: KingBucketNNUEWeights { core.weights }

    public init(
        version: UInt32 = 1,
        hiddenSize: Int,
        kingBuckets: Int = CloverNNUENetwork.defaultKingBuckets,
        outputBuckets: Int = 8,
        quantization: KingBucketNNUEQuantization = KingBucketNNUEQuantization(),
        weights: KingBucketNNUEWeights
    ) throws(NativeChessModelError) {
        let config = KingBucketNNUEConfig(
            magic: Self.magic, version: version, hiddenSize: hiddenSize,
            kingBuckets: kingBuckets, outputBuckets: outputBuckets, activation: .screlu
        )
        self.core = try KingBucketNNUECore(config: config, quantization: quantization, weights: weights)
    }

    init(core: KingBucketNNUECore) {
        self.core = core
    }

    public static func load(from url: URL) throws(NativeChessModelError) -> CloverNNUENetwork {
        try load(fromData: try NativeChessFormatDetector.readFileData(at: url))
    }

    public static func load(fromData data: Data) throws(NativeChessModelError) -> CloverNNUENetwork {
        let core = try KingBucketNNUECore.load(
            fromData: data, expectedMagic: Self.magic,
            defaultKingBuckets: Self.defaultKingBuckets, includeKingBuckets: true, activation: .screlu
        )
        return CloverNNUENetwork(core: core)
    }

    public func encodeBinary() -> Data {
        core.encodeBinary(includeKingBuckets: true)
    }

    public func evaluateCentipawns(position: Chess) -> Int32 {
        core.evaluateCentipawns(position: position)
    }

    public func evaluateScalarReference(position: Chess) -> Int32 {
        core.evaluateScalarReference(position: position)
    }
}

public struct CloverNNUEAccumulator: Sendable, Equatable {
    private var core = KingBucketNNUEAccumulatorCore()

    public init() {}

    public mutating func reset(position: Chess, network: CloverNNUENetwork) {
        core.reset(position: position, core: network.core)
    }

    public mutating func applyDelta(before: Chess, move: ChessMove, network: CloverNNUENetwork) {
        core.applyDelta(before: before, move: move, core: network.core)
    }

    public func evaluateCentipawns(position: Chess, network: CloverNNUENetwork) -> Int32 {
        core.evaluateCentipawns(position: position, core: network.core)
    }
}
