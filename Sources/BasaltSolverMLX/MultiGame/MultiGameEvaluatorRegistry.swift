import BasaltSolver
import Foundation
import MLX

public enum MultiGameArchitectureKind: String, Sendable, Codable, CaseIterable, Equatable {
    case fairyStockfishNNUE = "fairy_stockfish_nnue"
    case crazyAraRISEv2 = "crazyara_risev2"
    case crazyAraAlphaVile = "crazyara_alphavile"
    case polygamesResNet = "polygames_resnet"
    case ludiiSpatialPattern = "ludii_spatial_pattern"

    public var ecosystem: MultiGameEcosystem {
        switch self {
        case .fairyStockfishNNUE: .fairyStockfish
        case .crazyAraRISEv2, .crazyAraAlphaVile: .crazyAra
        case .polygamesResNet: .polygames
        case .ludiiSpatialPattern: .ludii
        }
    }
}

public struct MultiGameManifestSpec: Sendable, Codable, Equatable {
    public let inputChannels: Int
    public let policyDim: Int
    public let hiddenDim: Int
    public let layerCount: Int
    public let nnueSpec: VariantNNUESpec?
    public let tupleVocabSize: Int

    public init(
        inputChannels: Int = 16,
        policyDim: Int = 64,
        hiddenDim: Int = 32,
        layerCount: Int = 2,
        nnueSpec: VariantNNUESpec? = nil,
        tupleVocabSize: Int = 256
    ) {
        self.inputChannels = max(1, inputChannels)
        self.policyDim = max(1, policyDim)
        self.hiddenDim = max(4, hiddenDim)
        self.layerCount = max(1, layerCount)
        self.nnueSpec = nnueSpec
        self.tupleVocabSize = max(4, tupleVocabSize)
    }
}

public struct MultiGameModelManifest: Sendable, Codable, Equatable {
    public let id: String
    public let ecosystem: MultiGameEcosystem
    public let architecture: MultiGameArchitectureKind
    public let variantName: String
    public let geometry: BoardGeometry
    public let spec: MultiGameManifestSpec

    public var inputChannels: Int { spec.inputChannels }
    public var policyDim: Int { spec.policyDim }
    public var hiddenDim: Int { spec.hiddenDim }
    public var layerCount: Int { spec.layerCount }
    public var nnueSpec: VariantNNUESpec? { spec.nnueSpec }
    public var tupleVocabSize: Int { spec.tupleVocabSize }

    public init(
        id: String,
        ecosystem: MultiGameEcosystem,
        architecture: MultiGameArchitectureKind,
        variantName: String,
        geometry: BoardGeometry,
        spec: MultiGameManifestSpec = MultiGameManifestSpec()
    ) {
        self.id = id
        self.ecosystem = ecosystem
        self.architecture = architecture
        self.variantName = variantName
        self.geometry = geometry
        self.spec = spec
    }
}

public enum MultiGameEvaluatorInput {
    case variantPosition(VariantBoardPosition)
    case boardPlanesNHWC(MLXArray, patternIDs: MLXArray? = nil)
}

public enum MultiGameEvaluatorInstance {
    case fairyStockfish(FairyStockfishVariantNNUENetwork)
    case crazyAraRISEv2(CrazyAraRISEv2Model)
    case crazyAraAlphaVile(CrazyAraAlphaVileModel)
    case polygames(PolygamesResNetModel)
    case ludii(LudiiSpatialPatternModel)

    public var ecosystem: MultiGameEcosystem { architecture.ecosystem }

    public var architecture: MultiGameArchitectureKind {
        switch self {
        case .fairyStockfish: .fairyStockfishNNUE
        case .crazyAraRISEv2: .crazyAraRISEv2
        case .crazyAraAlphaVile: .crazyAraAlphaVile
        case .polygames: .polygamesResNet
        case .ludii: .ludiiSpatialPattern
        }
    }

    public var geometry: BoardGeometry {
        switch self {
        case .fairyStockfish(let net): net.spec.geometry
        case .crazyAraRISEv2(let model): model.config.geometry
        case .crazyAraAlphaVile(let model): model.config.geometry
        case .polygames(let model): model.config.geometry
        case .ludii(let model): model.config.geometry
        }
    }

    public func evaluate(input: MultiGameEvaluatorInput) throws(MultiGameModelError) -> [MultiGameEvaluation] {
        switch (self, input) {
        case (.fairyStockfish(let net), .variantPosition(let pos)):
            guard pos.geometry == net.spec.geometry else {
                throw .mismatchedInput(
                    ecosystem: .fairyStockfish,
                    reason: "Expected geometry \(net.spec.geometry), got \(pos.geometry)"
                )
            }
            return [net.evaluate(position: pos)]
        case (.crazyAraRISEv2(let model), .boardPlanesNHWC(let planes, _)):
            return try model.evaluate(boardPlanesNHWC: planes)
        case (.crazyAraAlphaVile(let model), .boardPlanesNHWC(let planes, _)):
            return try model.evaluate(boardPlanesNHWC: planes)
        case (.polygames(let model), .boardPlanesNHWC(let planes, _)):
            return try model.evaluate(boardPlanesNHWC: planes)
        case (.ludii(let model), .boardPlanesNHWC(let planes, let patternIDs)):
            return try model.evaluate(boardPlanesNHWC: planes, patternIDs: patternIDs)
        default:
            throw .mismatchedInput(
                ecosystem: ecosystem,
                reason: "Input kind does not match \(architecture.rawValue)"
            )
        }
    }

    public func evaluateSingle(input: MultiGameEvaluatorInput) throws(MultiGameModelError) -> MultiGameEvaluation {
        let batch = try evaluate(input: input)
        guard let first = batch.first else {
            throw .invalidTensorShape("Empty evaluation batch")
        }
        return first
    }
}

public struct MultiGameEvaluatorRegistry: Sendable {
    private var manifestsByID: [String: MultiGameModelManifest]

    public static let defaultManifests: [MultiGameModelManifest] = [
        MultiGameModelManifest(
            id: "fairy-stockfish-crazyhouse",
            ecosystem: .fairyStockfish,
            architecture: .fairyStockfishNNUE,
            variantName: "crazyhouse",
            geometry: .crazyhouse,
            spec: MultiGameManifestSpec(
                inputChannels: 1, policyDim: 1, hiddenDim: 64, layerCount: 3,
                nnueSpec: .crazyhouse(halfKADim: 64, kingBucketCount: 8, l2Dim: 16, l3Dim: 16)
            )
        ),
        MultiGameModelManifest(
            id: "fairy-stockfish-shogi",
            ecosystem: .fairyStockfish,
            architecture: .fairyStockfishNNUE,
            variantName: "shogi",
            geometry: .shogi,
            spec: MultiGameManifestSpec(
                inputChannels: 1, policyDim: 1, hiddenDim: 64, layerCount: 3,
                nnueSpec: .shogi(halfKADim: 64, kingBucketCount: 9, l2Dim: 16, l3Dim: 16)
            )
        ),
        MultiGameModelManifest(
            id: "fairy-stockfish-xiangqi",
            ecosystem: .fairyStockfish,
            architecture: .fairyStockfishNNUE,
            variantName: "xiangqi",
            geometry: .xiangqi,
            spec: MultiGameManifestSpec(
                inputChannels: 1, policyDim: 1, hiddenDim: 64, layerCount: 3,
                nnueSpec: .xiangqi(halfKADim: 64, kingBucketCount: 9, l2Dim: 16, l3Dim: 16)
            )
        ),
        MultiGameModelManifest(
            id: "fairy-stockfish-capablanca",
            ecosystem: .fairyStockfish,
            architecture: .fairyStockfishNNUE,
            variantName: "capablanca",
            geometry: .capablanca,
            spec: MultiGameManifestSpec(
                inputChannels: 1, policyDim: 1, hiddenDim: 64, layerCount: 3,
                nnueSpec: .capablanca(halfKADim: 64, kingBucketCount: 8, l2Dim: 16, l3Dim: 16)
            )
        ),
        MultiGameModelManifest(
            id: "crazyara-risev2-crazyhouse",
            ecosystem: .crazyAra,
            architecture: .crazyAraRISEv2,
            variantName: "crazyhouse",
            geometry: .crazyhouse,
            spec: MultiGameManifestSpec(inputChannels: 52, policyDim: 2272, hiddenDim: 32, layerCount: 2)
        ),
        MultiGameModelManifest(
            id: "crazyara-alphavile-chess",
            ecosystem: .crazyAra,
            architecture: .crazyAraAlphaVile,
            variantName: "chess",
            geometry: .chess,
            spec: MultiGameManifestSpec(inputChannels: 52, policyDim: 1858, hiddenDim: 32, layerCount: 2)
        ),
        MultiGameModelManifest(
            id: "polygames-hex9",
            ecosystem: .polygames,
            architecture: .polygamesResNet,
            variantName: "hex9",
            geometry: .hex(size: 9),
            spec: MultiGameManifestSpec(inputChannels: 12, policyDim: 81, hiddenDim: 32, layerCount: 2)
        ),
        MultiGameModelManifest(
            id: "ludii-spatial-generic",
            ecosystem: .ludii,
            architecture: .ludiiSpatialPattern,
            variantName: "ludii_grid",
            geometry: BoardGeometry(width: 7, height: 7),
            spec: MultiGameManifestSpec(inputChannels: 10, policyDim: 49, hiddenDim: 32, layerCount: 2, tupleVocabSize: 256)
        ),
    ]

    public static let `default` = MultiGameEvaluatorRegistry()

    public init(manifests: [MultiGameModelManifest] = Self.defaultManifests) {
        var map: [String: MultiGameModelManifest] = [:]
        map.reserveCapacity(manifests.count)
        for m in manifests { map[m.id] = m }
        self.manifestsByID = map
    }

    public mutating func register(_ manifest: MultiGameModelManifest) {
        manifestsByID[manifest.id] = manifest
    }

    public func manifest(for id: String) -> MultiGameModelManifest? {
        manifestsByID[id]
    }

    public func manifests(for ecosystem: MultiGameEcosystem) -> [MultiGameModelManifest] {
        manifestsByID.values.filter { $0.ecosystem == ecosystem }.sorted { $0.id < $1.id }
    }

    public func allManifests() -> [MultiGameModelManifest] {
        manifestsByID.values.sorted { $0.id < $1.id }
    }

    public func buildEvaluator(id: String, seed: UInt64 = 1) throws(MultiGameModelError) -> MultiGameEvaluatorInstance {
        guard let manifest = manifestsByID[id] else { throw .unknownManifest(id) }
        return try buildEvaluator(for: manifest, seed: seed)
    }

    public func buildEvaluator(
        for manifest: MultiGameModelManifest, seed: UInt64 = 1
    ) throws(MultiGameModelError) -> MultiGameEvaluatorInstance {
        guard manifest.architecture.ecosystem == manifest.ecosystem else {
            throw .invalidSpecification(
                "Manifest '\(manifest.id)' ecosystem '\(manifest.ecosystem.rawValue)' mismatches architecture '\(manifest.architecture.rawValue)'"
            )
        }
        switch manifest.architecture {
        case .fairyStockfishNNUE:
            return .fairyStockfish(try buildFairyStockfish(manifest: manifest, seed: seed))
        case .crazyAraRISEv2:
            return .crazyAraRISEv2(buildCrazyAraRISEv2(manifest: manifest))
        case .crazyAraAlphaVile:
            return .crazyAraAlphaVile(buildCrazyAraAlphaVile(manifest: manifest, seed: seed))
        case .polygamesResNet:
            return .polygames(buildPolygames(manifest: manifest))
        case .ludiiSpatialPattern:
            return .ludii(buildLudii(manifest: manifest))
        }
    }
}

extension MultiGameEvaluatorRegistry {
    private func buildFairyStockfish(
        manifest: MultiGameModelManifest, seed: UInt64
    ) throws(MultiGameModelError) -> FairyStockfishVariantNNUENetwork {
        let halfKA = max(8, (manifest.hiddenDim / 8) * 8)
        let spec = manifest.nnueSpec ?? VariantNNUESpec(
            geometry: manifest.geometry,
            halfKADim: halfKA,
            stack: VariantNNUEStackDims(l1Dim: halfKA * 2, l2Dim: 16, l3Dim: 16),
            options: VariantNNUEFeatureOptions(kingBucketCount: 8)
        )
        return try FairyStockfishVariantNNUENetwork(
            weights: try FairyStockfishVariantNNUEWeights.synthetic(spec: spec, seed: seed)
        )
    }

    private func buildCrazyAraRISEv2(manifest: MultiGameModelManifest) -> CrazyAraRISEv2Model {
        CrazyAraRISEv2Model(config: CrazyAraRISEv2Config(
            geometry: manifest.geometry,
            inputChannels: manifest.inputChannels,
            trunk: CrazyAraRISEBlockSpec(stemChannels: manifest.hiddenDim, numBlocks: manifest.layerCount),
            heads: CrazyAraHeadDims(policyDim: manifest.policyDim)
        ))
    }

    private func buildCrazyAraAlphaVile(manifest: MultiGameModelManifest, seed: UInt64) -> CrazyAraAlphaVileModel {
        CrazyAraAlphaVileModel(
            config: CrazyAraAlphaVileConfig(
                geometry: manifest.geometry,
                inputChannels: manifest.inputChannels,
                transformer: CrazyAraTransformerSpec(
                    stemChannels: manifest.hiddenDim,
                    convBlocks: 1,
                    dModel: manifest.hiddenDim,
                    numHeads: 4,
                    numTransformerLayers: manifest.layerCount,
                    ffnDim: manifest.hiddenDim * 2
                ),
                policyDim: manifest.policyDim
            ),
            seed: seed
        )
    }

    private func buildPolygames(manifest: MultiGameModelManifest) -> PolygamesResNetModel {
        PolygamesResNetModel(config: PolygamesResNetConfig(
            geometry: manifest.geometry,
            inputChannels: manifest.inputChannels,
            channels: manifest.hiddenDim,
            numBlocks: manifest.layerCount,
            heads: MultiGameConvHeadDims(policyDim: manifest.policyDim)
        ))
    }

    private func buildLudii(manifest: MultiGameModelManifest) -> LudiiSpatialPatternModel {
        LudiiSpatialPatternModel(config: LudiiSpatialPatternConfig(
            geometry: manifest.geometry,
            inputChannels: manifest.inputChannels,
            pattern: LudiiPatternSpec(
                tupleVocabSize: manifest.tupleVocabSize,
                convChannels: manifest.hiddenDim,
                convLayers: manifest.layerCount
            ),
            heads: MultiGameConvHeadDims(policyDim: manifest.policyDim)
        ))
    }
}
