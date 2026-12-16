import Foundation

public enum WeightLandscapeNodeKind: String, Codable, Sendable, Equatable {
    case basin
    case saddle
    case peak
}

public struct MergeTreeNode: Codable, Sendable, Equatable, Identifiable {
    public var id: Int
    public var alpha: Double
    public var beta: Double
    public var value: Double
    public var kind: WeightLandscapeNodeKind
    public var parentId: Int?

    public init(id: Int, alpha: Double, beta: Double, value: Double, kind: WeightLandscapeNodeKind, parentId: Int? = nil) {
        self.id = id
        self.alpha = alpha
        self.beta = beta
        self.value = value
        self.kind = kind
        self.parentId = parentId
    }
}

public struct LossLandscapeRequest: Codable, Sendable, Equatable {
    public var tensorName: String?
    public var gridSize: Int
    public var radius: Double
    public var seed: UInt64
    public var includeMergeTree: Bool

    public init(tensorName: String? = nil, gridSize: Int = 11, radius: Double = 0.25, seed: UInt64 = 42, includeMergeTree: Bool = true) {
        self.tensorName = tensorName
        self.gridSize = gridSize
        self.radius = radius
        self.seed = seed
        self.includeMergeTree = includeMergeTree
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        tensorName = try c.decodeIfPresent(String.self, forKey: .tensorName)
        gridSize = try c.decodeIfPresent(Int.self, forKey: .gridSize) ?? 11
        radius = try c.decodeIfPresent(Double.self, forKey: .radius) ?? 0.25
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 42
        includeMergeTree = try c.decodeIfPresent(Bool.self, forKey: .includeMergeTree) ?? true
    }

    public func validated() throws(BasaltError) -> LossLandscapeRequest {
        guard (3 ... 31).contains(gridSize) else {
            throw .invalidRequestStructure(details: "loss_landscape.gridSize must be in 3...31")
        }
        guard radius.isFinite, radius > 0, radius <= 5.0 else {
            throw .invalidRequestStructure(details: "loss_landscape.radius must be in (0, 5.0]")
        }
        return self
    }
}

public struct LossLandscapeResponse: Codable, Sendable, Equatable {
    public var tensorName: String
    public var gridSize: Int
    public var alphas: [Double]
    public var betas: [Double]
    public var surface: [[Double]]
    public var mergeTree: [MergeTreeNode]
    public var centerLoss: Double
    public var minLoss: Double
    public var maxLoss: Double
    public var saddleBarrier: Double
    public var mode: String

    public init(
        tensorName: String,
        gridSize: Int,
        alphas: [Double],
        betas: [Double],
        surface: [[Double]],
        mode: String = "filter_normalized"
    ) {
        self.tensorName = tensorName
        self.gridSize = gridSize
        self.alphas = alphas
        self.betas = betas
        self.surface = surface
        self.mergeTree = []
        self.centerLoss = 0
        self.minLoss = 0
        self.maxLoss = 0
        self.saddleBarrier = 0
        self.mode = mode
    }
}

public struct TDAMapperRequest: Codable, Sendable, Equatable {
    public var layerIndex: Int?
    public var kNeighbors: Int
    public var resolution: Int
    public var gain: Double
    public var sampleLimit: Int

    public init(layerIndex: Int? = nil, kNeighbors: Int = 6, resolution: Int = 6, gain: Double = 0.3, sampleLimit: Int = 128) {
        self.layerIndex = layerIndex
        self.kNeighbors = kNeighbors
        self.resolution = resolution
        self.gain = gain
        self.sampleLimit = sampleLimit
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        layerIndex = try c.decodeIfPresent(Int.self, forKey: .layerIndex)
        kNeighbors = try c.decodeIfPresent(Int.self, forKey: .kNeighbors) ?? 6
        resolution = try c.decodeIfPresent(Int.self, forKey: .resolution) ?? 6
        gain = try c.decodeIfPresent(Double.self, forKey: .gain) ?? 0.3
        sampleLimit = try c.decodeIfPresent(Int.self, forKey: .sampleLimit) ?? 128
    }

    public func validated() throws(BasaltError) -> TDAMapperRequest {
        guard (2 ... 32).contains(kNeighbors) else { throw .invalidRequestStructure(details: "tda_mapper.kNeighbors must be in 2...32") }
        guard (2 ... 16).contains(resolution) else { throw .invalidRequestStructure(details: "tda_mapper.resolution must be in 2...16") }
        guard gain.isFinite, (0.05 ... 0.95).contains(gain) else { throw .invalidRequestStructure(details: "tda_mapper.gain must be in [0.05, 0.95]") }
        guard (8 ... 512).contains(sampleLimit) else { throw .invalidRequestStructure(details: "tda_mapper.sampleLimit must be in 8...512") }
        return self
    }
}

public struct MapperNode: Codable, Sendable, Equatable, Identifiable {
    public var id: Int
    public var size: Int
    public var meanX: Double
    public var meanY: Double
    public var phaseAngle: Double
    public var meanDensity: Double
}

public struct MapperEdge: Codable, Sendable, Equatable, Identifiable {
    public var id: String { "\(source)-\(target)" }
    public var source: Int
    public var target: Int
    public var sharedCount: Int
}

public struct PersistenceBar: Codable, Sendable, Equatable, Identifiable {
    public var id: Int
    public var dimension: Int
    public var birth: Double
    public var death: Double
    public var persistence: Double
}

public struct TDAMapperResponse: Codable, Sendable, Equatable {
    public var nodes: [MapperNode]
    public var edges: [MapperEdge]
    public var h0Bars: [PersistenceBar]
    public var h1Bars: [PersistenceBar]
    public var cyclicScore: Double
    public var fragmentationCount: Int
}

public struct RMTSpectrumRequest: Codable, Sendable, Equatable {
    public var layerIndices: [Int]?
    public var includePerExpert: Bool
    public var maxLayers: Int

    public init(layerIndices: [Int]? = nil, includePerExpert: Bool = true, maxLayers: Int = 12) {
        self.layerIndices = layerIndices
        self.includePerExpert = includePerExpert
        self.maxLayers = maxLayers
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        layerIndices = try c.decodeIfPresent([Int].self, forKey: .layerIndices)
        includePerExpert = try c.decodeIfPresent(Bool.self, forKey: .includePerExpert) ?? true
        maxLayers = try c.decodeIfPresent(Int.self, forKey: .maxLayers) ?? 12
    }
}

public enum HTSRPhase: String, Codable, Sendable, Equatable {
    case mpBulk = "mp_bulk"
    case healthyHTSR = "healthy_htsr"
    case spinGlass = "spin_glass"
}

public struct RMTLayerDiagnostics: Codable, Sendable, Equatable, Identifiable {
    public var id: String { expertIndex.map { "\(layerName)#e\($0)" } ?? layerName }
    public var layerName: String
    public var layerIndex: Int
    public var expertIndex: Int?
    public var rows: Int
    public var columns: Int
    public var qRatio: Double
    public var mpLambdaMinus: Double
    public var mpLambdaPlus: Double
    public var alphaHill: Double
    public var logDetX: Double
    public var phase: HTSRPhase
    public var esdBins: [Double]
    public var esdDensities: [Double]
    public var mpDensities: [Double]
}

public struct RMTSpectrumResponse: Codable, Sendable, Equatable {
    public var layers: [RMTLayerDiagnostics]
    public var perExpert: [RMTLayerDiagnostics]
    public var meanAlpha: Double
    public var zeroDataAudit: Bool

    public init(layers: [RMTLayerDiagnostics], perExpert: [RMTLayerDiagnostics], meanAlpha: Double, zeroDataAudit: Bool) {
        self.layers = layers
        self.perExpert = perExpert
        self.meanAlpha = meanAlpha
        self.zeroDataAudit = zeroDataAudit
    }
}

public enum TrajectoryEmbeddingMethod: String, Codable, Sendable, CaseIterable, Identifiable {
    case mphate
    case pca3d
    case randproj3d
    case tsne3d

    public var id: String { rawValue }
}

public struct Trajectory3DRequest: Codable, Sendable, Equatable {
    public var checkpoints: [[Double]]?
    public var layerIndex: Int?
    public var method: TrajectoryEmbeddingMethod
    public var kNeighbors: Int
    public var epochLabels: [Int]?

    public init(checkpoints: [[Double]]? = nil, layerIndex: Int? = nil, method: TrajectoryEmbeddingMethod = .mphate, kNeighbors: Int = 5, epochLabels: [Int]? = nil) {
        self.checkpoints = checkpoints
        self.layerIndex = layerIndex
        self.method = method
        self.kNeighbors = kNeighbors
        self.epochLabels = epochLabels
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        checkpoints = try c.decodeIfPresent([[Double]].self, forKey: .checkpoints)
        layerIndex = try c.decodeIfPresent(Int.self, forKey: .layerIndex)
        method = try c.decodeIfPresent(TrajectoryEmbeddingMethod.self, forKey: .method) ?? .mphate
        kNeighbors = try c.decodeIfPresent(Int.self, forKey: .kNeighbors) ?? 5
        epochLabels = try c.decodeIfPresent([Int].self, forKey: .epochLabels)
    }

    public func validated() throws(BasaltError) -> Trajectory3DRequest {
        guard kNeighbors >= 1 else {
            throw .invalidRequestStructure(details: "trajectory_3d.kNeighbors must be >= 1")
        }
        if let checkpoints {
            guard let cols = checkpoints.first?.count, cols > 0 else {
                throw .invalidRequestStructure(details: "trajectory_3d.checkpoints must be non-empty")
            }
            for row in checkpoints {
                guard row.count == cols else {
                    throw .invalidRequestStructure(details: "trajectory_3d.checkpoints rows must have equal length")
                }
                guard row.allSatisfy(\.isFinite) else {
                    throw .invalidRequestStructure(details: "trajectory_3d.checkpoints values must be finite")
                }
            }
            if let epochLabels, epochLabels.count != checkpoints.count {
                throw .invalidRequestStructure(details: "trajectory_3d.epochLabels count must match checkpoints count")
            }
        }
        return self
    }
}

public struct TrajectoryPoint3D: Codable, Sendable, Equatable, Identifiable {
    public var id: Int
    public var epoch: Int
    public var unitIndex: Int
    public var label: String
    public var x: Double
    public var y: Double
    public var z: Double
    public var entropy: Double

    public init(id: Int, epoch: Int, unitIndex: Int, label: String, coordinates: [Double], entropy: Double) {
        self.id = id
        self.epoch = epoch
        self.unitIndex = unitIndex
        self.label = label
        self.x = coordinates.indices.contains(0) ? coordinates[0] : 0
        self.y = coordinates.indices.contains(1) ? coordinates[1] : 0
        self.z = coordinates.indices.contains(2) ? coordinates[2] : 0
        self.entropy = entropy
    }
}

public struct EmbeddingFaithfulness: Codable, Sendable, Equatable {
    public var trustworthiness: Double
    public var continuity: Double
    public var stress1: Double
    public var faithful: Bool
    public var warning: String?
}

public struct Trajectory3DResponse: Codable, Sendable, Equatable {
    public var method: TrajectoryEmbeddingMethod
    public var optimalDiffusionTime: Double
    public var points: [TrajectoryPoint3D]
    public var backgroundPoints: [TrajectoryPoint3D]
    public var faithfulness: EmbeddingFaithfulness

    public init(
        method: TrajectoryEmbeddingMethod,
        optimalDiffusionTime: Double,
        points: [TrajectoryPoint3D],
        faithfulness: EmbeddingFaithfulness,
        backgroundPoints: [TrajectoryPoint3D] = []
    ) {
        self.method = method
        self.optimalDiffusionTime = optimalDiffusionTime
        self.points = points
        self.backgroundPoints = backgroundPoints
        self.faithfulness = faithfulness
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        method = try c.decode(TrajectoryEmbeddingMethod.self, forKey: .method)
        optimalDiffusionTime = try c.decode(Double.self, forKey: .optimalDiffusionTime)
        points = try c.decode([TrajectoryPoint3D].self, forKey: .points)
        backgroundPoints = try c.decodeIfPresent([TrajectoryPoint3D].self, forKey: .backgroundPoints) ?? []
        faithfulness = try c.decode(EmbeddingFaithfulness.self, forKey: .faithfulness)
    }
}

public struct OutlierMigrationComparison: Codable, Sendable, Equatable {
    public var method: String
    public var alpha: Double
    public var rawActGrid: [[Double]]
    public var smoothedActGrid: [[Double]]
    public var rawWeightGrid: [[Double]]
    public var scaledWeightGrid: [[Double]]
    public var peakReductionRatio: Double
}

public struct TokenExpertRoutingTrace: Codable, Sendable, Equatable, Identifiable {
    public var id: Int { tokenIndex }
    public var tokenIndex: Int
    public var token: String
    public var layer: Int
    public var primaryExpert: Int
    public var affinities: [Double]

    public init(tokenIndex: Int, token: String, layer: Int, primaryExpert: Int, affinities: [Double]) {
        self.tokenIndex = tokenIndex
        self.token = token
        self.layer = layer
        self.primaryExpert = primaryExpert
        self.affinities = affinities
    }
}

public struct SpatialMoEVoxel: Codable, Sendable, Equatable, Identifiable {
    public var id: Int
    public var x: Double
    public var y: Double
    public var z: Double
    public var primaryExpert: Int
    public var weight: Double
}

public struct SpatialMoEFrame: Codable, Sendable, Equatable, Identifiable {
    public var id: Int { step }
    public var step: Int
    public var timestamp: Double
    public var voxels: [SpatialMoEVoxel]
}
