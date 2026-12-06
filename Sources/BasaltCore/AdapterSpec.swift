import Foundation

public enum OrthogonalParameterization: String, Sendable, Codable, CaseIterable, Equatable {
    case matrixExp
    case cayley
}

public enum AdapterFamily: Sendable, Equatable {
    case lora(scale: Float = 20.0)
    case dora(scale: Float = 20.0)
    case qalora(groupSize: Int = 64, scale: Float = 10.0)
    case adalora(targetAverageRank: Int, scale: Float = 10.0)
    case phm(hypercomplexDim: Int, sharedBasis: Bool = true, scale: Float = 20.0)
    case oft(parameterization: OrthogonalParameterization = .cayley, blockShared: Bool = false)
    case moeLoRA(numExperts: Int = 4, topK: Int? = 2, sharedA: Bool = true, scale: Float = 10.0, loadBalanceWeight: Float = 0.01)
}

public enum AdapterMethod: Sendable, Codable, Equatable {
    case lora(rank: Int, scale: Float = 20.0)
    case dora(rank: Int, scale: Float = 20.0)
    case qalora(rank: Int, groupSize: Int = 64, scale: Float = 10.0)
    case adalora(initRank: Int, targetAverageRank: Int, scale: Float = 10.0)
    case phm(hypercomplexDim: Int, factorRank: Int = 1, sharedBasis: Bool = true, scale: Float = 20.0)
    case oft(blockSize: Int, parameterization: OrthogonalParameterization = .cayley, blockShared: Bool = false)
    case moeLoRA(MoELoRAConfig)

    public static let allowedRanks = 1...64
    public static let allowedHypercomplexDims = 1...64
    public static let allowedBlockSizes = 2...256

    public var scale: Float {
        switch self {
        case .lora(_, let scale), .dora(_, let scale), .qalora(_, _, let scale),
             .adalora(_, _, let scale), .phm(_, _, _, let scale):
            scale
        case .oft:
            1.0
        case .moeLoRA(let config):
            config.scale
        }
    }

    public static func oftLayerParameterCount(inputDim: Int, blockSize: Int, blockShared: Bool) -> Int {
        guard inputDim > 0, blockSize >= 2, inputDim.isMultiple(of: blockSize) else { return 0 }
        let freePerBlock = blockSize * (blockSize - 1) / 2
        let blockCount = blockShared ? 1 : inputDim / blockSize
        return blockCount * freePerBlock
    }

    public func parameterCount(inputDim: Int, outputDim: Int, layerCount: Int = 1) -> Int {
        guard layerCount > 0, inputDim > 0, outputDim > 0 else { return 0 }
        return layerCount * singleLayerParameterCount(inputDim: inputDim, outputDim: outputDim, layerCount: layerCount)
    }

    private func singleLayerParameterCount(inputDim: Int, outputDim: Int, layerCount: Int) -> Int {
        switch self {
        case .lora(let rank, _):
            return rank > 0 ? rank * (inputDim + outputDim) : 0
        case .dora(let rank, _):
            return rank > 0 ? rank * (inputDim + outputDim) + outputDim : 0
        case .qalora(let rank, let groupSize, _):
            guard rank > 0, groupSize > 0, inputDim.isMultiple(of: groupSize) else { return 0 }
            return rank * (inputDim / groupSize + outputDim)
        case .adalora(let initRank, _, _):
            return initRank > 0 ? initRank * (inputDim + outputDim + 1) : 0
        case .phm(let hypercomplexDim, let factorRank, let sharedBasis, _):
            guard hypercomplexDim > 0, factorRank > 0 else { return 0 }
            let basisCube = hypercomplexDim * hypercomplexDim * hypercomplexDim
            let perLayerBasis = sharedBasis ? (basisCube / max(1, layerCount)) : basisCube
            return perLayerBasis + factorRank * (inputDim + outputDim)
        case .oft(let blockSize, _, let blockShared):
            return layerCount * Self.oftLayerParameterCount(
                inputDim: inputDim,
                blockSize: blockSize,
                blockShared: blockShared
            )
        case .moeLoRA(let config):
            return layerCount * config.parameterCount(inputDim: inputDim, outputDim: outputDim)
        }
    }

    public func parameterCount(projections: [(inputDim: Int, outputDim: Int)]) -> Int {
        let valid = projections.filter { $0.inputDim > 0 && $0.outputDim > 0 }
        guard !valid.isEmpty else { return 0 }
        switch self {
        case .lora, .dora, .qalora, .adalora:
            return loRALikeParameterCount(valid: valid)
        case .phm(let hypercomplexDim, let factorRank, let sharedBasis, _):
            guard hypercomplexDim > 0, factorRank > 0 else { return 0 }
            let basisCube = hypercomplexDim * hypercomplexDim * hypercomplexDim
            let basisParams = sharedBasis ? basisCube : valid.count * basisCube
            return basisParams + valid.reduce(0) { $0 + factorRank * ($1.inputDim + $1.outputDim) }
        case .oft(let blockSize, _, let blockShared):
            return valid.reduce(0) {
                $0 + Self.oftLayerParameterCount(inputDim: $1.inputDim, blockSize: blockSize, blockShared: blockShared)
            }
        case .moeLoRA(let config):
            return valid.reduce(0) { $0 + config.parameterCount(inputDim: $1.inputDim, outputDim: $1.outputDim) }
        }
    }

    private func loRALikeParameterCount(valid: [(inputDim: Int, outputDim: Int)]) -> Int {
        switch self {
        case .lora(let rank, _):
            guard rank > 0 else { return 0 }
            return valid.reduce(0) { $0 + rank * ($1.inputDim + $1.outputDim) }
        case .dora(let rank, _):
            guard rank > 0 else { return 0 }
            return valid.reduce(0) { $0 + rank * ($1.inputDim + $1.outputDim) + $1.outputDim }
        case .qalora(let rank, let groupSize, _):
            guard rank > 0, groupSize > 0 else { return 0 }
            return valid.reduce(0) {
                $1.inputDim.isMultiple(of: groupSize) ? ($0 + rank * ($1.inputDim / groupSize + $1.outputDim)) : $0
            }
        case .adalora(let initRank, _, _):
            guard initRank > 0 else { return 0 }
            return valid.reduce(0) { $0 + initRank * ($1.inputDim + $1.outputDim + 1) }
        case .phm, .oft, .moeLoRA:
            return 0
        }
    }

    public func validate(prefix: String = "adapter") throws(BasaltError) {
        switch self {
        case .lora(let rank, let scale), .dora(let rank, let scale):
            guard Self.allowedRanks.contains(rank) else {
                throw .invalidRequestStructure(details: "\(prefix): rank must be in \(Self.allowedRanks)")
            }
            guard scale.isFinite else {
                throw .invalidRequestStructure(details: "\(prefix): scale must be finite")
            }
        case .qalora(let rank, let groupSize, let scale):
            try QALoRAConfig(rank: rank, groupSize: groupSize, scale: scale).validate(prefix: prefix)
        case .adalora(let initRank, let targetAverageRank, let scale):
            try AdaLoRARankScheduleConfig(initRank: initRank, targetAverageRank: targetAverageRank).validate()
            guard scale.isFinite else {
                throw .invalidRequestStructure(details: "\(prefix): scale must be finite")
            }
        case .phm(let hypercomplexDim, let factorRank, _, let scale):
            guard Self.allowedHypercomplexDims.contains(hypercomplexDim) else {
                throw .invalidRequestStructure(details: "\(prefix): hypercomplexDim must be in \(Self.allowedHypercomplexDims)")
            }
            guard Self.allowedRanks.contains(factorRank) else {
                throw .invalidRequestStructure(details: "\(prefix): factorRank must be in \(Self.allowedRanks)")
            }
            guard scale.isFinite else {
                throw .invalidRequestStructure(details: "\(prefix): scale must be finite")
            }
        case .oft(let blockSize, _, _):
            guard Self.allowedBlockSizes.contains(blockSize) else {
                throw .invalidRequestStructure(details: "\(prefix): blockSize must be in \(Self.allowedBlockSizes)")
            }
        case .moeLoRA(let config):
            try config.validate(prefix: prefix)
        }
    }

    public func validate(inputDim: Int, outputDim: Int, prefix: String = "adapter") throws(BasaltError) {
        try validate(prefix: prefix)
        guard inputDim > 0, outputDim > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): inputDim (\(inputDim)) and outputDim (\(outputDim)) must be positive")
        }
        switch self {
        case .lora, .dora, .adalora, .moeLoRA:
            return
        case .qalora(let rank, let groupSize, let scale):
            try QALoRAConfig(rank: rank, groupSize: groupSize, scale: scale)
                .validate(inputDim: inputDim, outputDim: outputDim, prefix: prefix)
        case .phm(let hypercomplexDim, _, _, _):
            guard inputDim % hypercomplexDim == 0, outputDim % hypercomplexDim == 0 else {
                throw .invalidRequestStructure(
                    details: "\(prefix): inputDim (\(inputDim)) and outputDim (\(outputDim)) must be divisible by hypercomplexDim (\(hypercomplexDim))"
                )
            }
        case .oft(let blockSize, _, _):
            guard inputDim.isMultiple(of: blockSize) else {
                throw .invalidRequestStructure(
                    details: "\(prefix): inputDim (\(inputDim)) must be divisible by blockSize (\(blockSize))"
                )
            }
        }
    }
}

public struct AdapterSpec: Sendable, Codable, Equatable {
    public var method: AdapterMethod
    public var layers: [Int]?
    public var targetSuffixes: [String]?

    public init(method: AdapterMethod, layers: [Int]? = nil, targetSuffixes: [String]? = nil) {
        self.method = method
        self.layers = layers
        self.targetSuffixes = targetSuffixes
    }

    public func validate(prefix: String = "adapter") throws(BasaltError) {
        try method.validate(prefix: prefix)
        if let layers, layers.isEmpty || layers.contains(where: { $0 < 0 }) {
            throw .invalidRequestStructure(details: "\(prefix): layers must be a non-empty list of non-negative layer indices")
        }
        if let targetSuffixes, targetSuffixes.isEmpty || targetSuffixes.contains(where: \.isEmpty) {
            throw .invalidRequestStructure(details: "\(prefix): targetSuffixes must be non-empty strings")
        }
    }

    public func matchingBudget(
        to family: AdapterFamily,
        projections: [(inputDim: Int, outputDim: Int)]
    ) throws(BasaltError) -> AdapterSpec {
        try validate(prefix: "adapter")
        let matched = try method.matchingBudget(to: family, projections: projections)
        return AdapterSpec(method: matched, layers: layers, targetSuffixes: targetSuffixes)
    }

    public func matchingBudget(
        to family: AdapterFamily,
        inputDim: Int,
        outputDim: Int,
        layerCount: Int = 1
    ) throws(BasaltError) -> AdapterSpec {
        try validate(prefix: "adapter")
        let matched = try method.matchingBudget(to: family, inputDim: inputDim, outputDim: outputDim, layerCount: layerCount)
        return AdapterSpec(method: matched, layers: layers, targetSuffixes: targetSuffixes)
    }
}
