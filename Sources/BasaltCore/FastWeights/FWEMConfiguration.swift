import Foundation

public enum FWEMStatePrecision: String, Codable, Sendable, CaseIterable, Equatable {
    case float32 = "fp32"
    case bfloat16 = "bf16"

    public var bytesPerElement: Int {
        switch self {
        case .float32: 4
        case .bfloat16: 2
        }
    }
}

public struct FWEMWriterDimensions: Sendable, Equatable {
    public var embHidden: Int
    public var headHidden: Int
    public var headLayers: Int
    public var layerHeads: Int
    public var layerHidden: Int

    public init(
        embHidden: Int,
        headHidden: Int,
        headLayers: Int = 2,
        layerHeads: Int = 20,
        layerHidden: Int
    ) {
        self.embHidden = embHidden
        self.headHidden = headHidden
        self.headLayers = headLayers
        self.layerHeads = layerHeads
        self.layerHidden = layerHidden
    }
}

public struct FWEMReadLimits: Sendable, Equatable {
    public var maxReads: Int
    public var answerReads: Int

    public static let standard = FWEMReadLimits(maxReads: 64, answerReads: 128)

    public init(maxReads: Int = 64, answerReads: Int = 128) {
        self.maxReads = maxReads
        self.answerReads = answerReads
    }
}

public struct FWEMLoRASpec: Sendable, Equatable {
    public var rank: Int
    public var alpha: Float
    public var targets: [String]

    public static let disabled = FWEMLoRASpec(rank: 0, alpha: 0, targets: [])

    public init(rank: Int = 16, alpha: Float = 32, targets: [String] = []) {
        self.rank = rank
        self.alpha = alpha
        self.targets = targets
    }
}

public struct FWEMModelConfig: Codable, Sendable, Equatable {
    public var lm: String
    public var revision: String?
    public var expansion: Int
    public var embHidden: Int
    public var headHidden: Int
    public var headLayers: Int
    public var layerHeads: Int
    public var layerHidden: Int
    public var maxReads: Int
    public var answerReads: Int
    public var lora: Int
    public var loraAlpha: Float
    public var loraTargets: [String]

    enum CodingKeys: String, CodingKey {
        case lm, revision, expansion
        case embHidden = "emb_hidden"
        case headHidden = "head_hidden"
        case headLayers = "head_layers"
        case layerHeads = "layer_heads"
        case layerHidden = "layer_hidden"
        case maxReads = "max_reads"
        case answerReads = "answer_reads"
        case lora
        case loraAlpha = "lora_alpha"
        case loraTargets = "lora_targets"
    }

    public init(
        lm: String,
        revision: String? = nil,
        expansion: Int = 4,
        writer: FWEMWriterDimensions,
        reads: FWEMReadLimits = .standard,
        lora: FWEMLoRASpec = .disabled
    ) {
        self.lm = lm
        self.revision = revision
        self.expansion = expansion
        self.embHidden = writer.embHidden
        self.headHidden = writer.headHidden
        self.headLayers = writer.headLayers
        self.layerHeads = writer.layerHeads
        self.layerHidden = writer.layerHidden
        self.maxReads = reads.maxReads
        self.answerReads = reads.answerReads
        self.lora = lora.rank
        self.loraAlpha = lora.alpha
        self.loraTargets = lora.targets
    }

    public var loraScale: Float {
        lora > 0 ? loraAlpha / Float(lora) : 0
    }
}

public struct FWEMCheckpointConfig: Codable, Sendable, Equatable {
    public static let supportedFormat = "fwem-safetensors-v1"
    public static let maxFastWeightElements = 256 * 1024 * 1024
    public static let maxAdapterParameterElements = 512 * 1024 * 1024
    public static let maxReadBudget = 16_384
    public static let maxLoRARank = 512
    public static let maxHiddenSize = 65_536

    public let format: String
    public let step: Int
    public let model: FWEMModelConfig

    public init(format: String = supportedFormat, step: Int = 0, model: FWEMModelConfig) {
        self.format = format
        self.step = step
        self.model = model
    }

    public static func isFWEMConfig(_ json: [String: Any]) -> Bool {
        (json["format"] as? String) == supportedFormat
    }

    public func validated(hiddenSize: Int) throws(BasaltError) -> FWEMValidatedGeometry {
        guard format == Self.supportedFormat else {
            throw .modelConfigurationInvalid(
                path: "fwem",
                reason: "Unsupported FWEM format '\(format)'; expected '\(Self.supportedFormat)'"
            )
        }
        guard hiddenSize >= 1, hiddenSize <= Self.maxHiddenSize else {
            throw .modelConfigurationInvalid(path: "fwem", reason: "hiddenSize must be in 1...\(Self.maxHiddenSize)")
        }
        let m = model
        guard m.expansion >= 1 else {
            throw .modelConfigurationInvalid(path: "fwem", reason: "expansion must be >= 1")
        }
        let neuronCount = try Self.checkedMul(hiddenSize, m.expansion, label: "expansion * hiddenSize")
        let matrixElements = try Self.checkedMul(neuronCount, hiddenSize, label: "neuronCount * hiddenSize")
        let totalFastElements = try Self.checkedMul(matrixElements, 2, label: "fast weight MLP elements")
        guard totalFastElements <= Self.maxFastWeightElements else {
            throw .modelConfigurationInvalid(
                path: "fwem",
                reason: "Fast weight MLP exceeds safety cap of \(Self.maxFastWeightElements) elements"
            )
        }
        try validateSubmodules(hiddenSize: hiddenSize)
        try validateParameterBudget(hiddenSize: hiddenSize)
        return FWEMValidatedGeometry(
            hiddenSize: hiddenSize,
            neuronCount: neuronCount,
            headDim: hiddenSize / m.layerHeads,
            totalFastWeightElements: totalFastElements
        )
    }

    public func resolvedReadLimits(options: FWEMRuntimeOptions) throws(BasaltError) -> FWEMReadLimits {
        let maxReads = options.maxReadsOverride ?? model.maxReads
        let answerReads = options.answerReadsOverride ?? model.answerReads
        guard maxReads >= 0, answerReads >= maxReads, answerReads <= Self.maxReadBudget else {
            throw .invalidRequestStructure(
                details: "Effective FWEM read limits require 0 <= maxReads (\(maxReads)) <= answerReads (\(answerReads)) <= \(Self.maxReadBudget)"
            )
        }
        return FWEMReadLimits(maxReads: maxReads, answerReads: answerReads)
    }

    private func validateSubmodules(hiddenSize: Int) throws(BasaltError) {
        let m = model
        guard m.headLayers >= 1, m.headLayers <= 16 else {
            throw .modelConfigurationInvalid(path: "fwem", reason: "head_layers must be in 1...16")
        }
        guard m.layerHeads >= 1, hiddenSize % m.layerHeads == 0 else {
            throw .modelConfigurationInvalid(
                path: "fwem",
                reason: "hiddenSize (\(hiddenSize)) must be divisible by layer_heads (\(m.layerHeads))"
            )
        }
        guard m.embHidden >= 1, m.headHidden >= 1, m.layerHidden >= 1 else {
            throw .modelConfigurationInvalid(path: "fwem", reason: "emb_hidden, head_hidden, and layer_hidden must be >= 1")
        }
        guard m.maxReads >= 0, m.answerReads >= m.maxReads, m.answerReads <= Self.maxReadBudget else {
            throw .modelConfigurationInvalid(path: "fwem", reason: "requires 0 <= max_reads <= answer_reads <= \(Self.maxReadBudget)")
        }
        guard m.lora >= 0, m.lora <= Self.maxLoRARank, m.loraAlpha.isFinite, m.loraAlpha >= 0 else {
            throw .modelConfigurationInvalid(path: "fwem", reason: "lora must be in 0...\(Self.maxLoRARank) with finite non-negative lora_alpha")
        }
    }

    private func validateParameterBudget(hiddenSize: Int) throws(BasaltError) {
        let m = model
        let d2 = try Self.checkedMul(hiddenSize, 2, label: "2 * hiddenSize")
        let embParams = try Self.checkedAdd(
            try Self.checkedMul(d2, m.embHidden, label: "writer.emb0"),
            try Self.checkedMul(m.embHidden, hiddenSize, label: "writer.emb2"),
            label: "writer.emb"
        )
        let headParams = try Self.checkedAdd(
            try Self.checkedMul(hiddenSize, m.headHidden, label: "writer.head0"),
            try Self.checkedMul(m.headHidden, d2, label: "writer.head2"),
            label: "writer.head"
        )
        let attnPerLayer = try Self.checkedMul(try Self.checkedMul(hiddenSize, hiddenSize, label: "d*d"), 4, label: "writer.attn")
        let ffnPerLayer = try Self.checkedMul(try Self.checkedMul(hiddenSize, m.layerHidden, label: "d*layerHidden"), 3, label: "writer.ffn")
        let layersParams = try Self.checkedMul(try Self.checkedAdd(attnPerLayer, ffnPerLayer, label: "writer.layer"), m.headLayers, label: "writer.layers")
        let readerParams = try Self.checkedAdd(try Self.checkedMul(try Self.checkedMul(hiddenSize, hiddenSize, label: "reader.d*d"), 2, label: "reader.proj"), hiddenSize, label: "reader")
        let total = try Self.checkedAdd(
            try Self.checkedAdd(embParams, headParams, label: "emb+head"),
            try Self.checkedAdd(layersParams, readerParams, label: "layers+reader"),
            label: "adapter total"
        )
        guard total <= Self.maxAdapterParameterElements else {
            throw .modelConfigurationInvalid(
                path: "fwem",
                reason: "FWEM adapter parameter count (\(total)) exceeds safety cap of \(Self.maxAdapterParameterElements)"
            )
        }
    }

    private static func checkedMul(_ a: Int, _ b: Int, label: String) throws(BasaltError) -> Int {
        let (product, overflow) = a.multipliedReportingOverflow(by: b)
        guard !overflow else {
            throw .modelConfigurationInvalid(path: "fwem", reason: "\(label) overflowed Int")
        }
        return product
    }

    private static func checkedAdd(_ a: Int, _ b: Int, label: String) throws(BasaltError) -> Int {
        let (sum, overflow) = a.addingReportingOverflow(b)
        guard !overflow else {
            throw .modelConfigurationInvalid(path: "fwem", reason: "\(label) overflowed Int")
        }
        return sum
    }
}

public struct FWEMValidatedGeometry: Sendable, Equatable {
    public let hiddenSize: Int
    public let neuronCount: Int
    public let headDim: Int
    public let totalFastWeightElements: Int

    public func memoryBytes(for precision: FWEMStatePrecision) -> Int {
        totalFastWeightElements * precision.bytesPerElement
    }
}

public struct FWEMRuntimeOptions: Codable, Sendable, Equatable {
    public var adapterPath: String
    public var activeWindow: Int
    public var evictChunkSize: Int
    public var gateThreshold: Float
    public var maxReadsOverride: Int? = nil
    public var answerReadsOverride: Int? = nil
    public var statePrecision: FWEMStatePrecision
    public var maxSessions: Int = 8
    public var persistSessions: Bool = false

    public init(
        adapterPath: String,
        activeWindow: Int = 8192,
        evictChunkSize: Int = 4096,
        gateThreshold: Float = 0.0,
        statePrecision: FWEMStatePrecision = .bfloat16
    ) {
        self.adapterPath = adapterPath
        self.activeWindow = activeWindow
        self.evictChunkSize = evictChunkSize
        self.gateThreshold = gateThreshold
        self.statePrecision = statePrecision
    }

    public func validated() throws(BasaltError) -> FWEMRuntimeOptions {
        guard !adapterPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "fwem adapterPath must not be empty")
        }
        guard activeWindow >= 1, evictChunkSize >= 1 else {
            throw .invalidRequestStructure(details: "fwem activeWindow and evictChunkSize must be >= 1")
        }
        guard gateThreshold.isFinite else {
            throw .invalidRequestStructure(details: "fwem gateThreshold must be finite")
        }
        guard maxSessions >= 1, maxSessions <= 64 else {
            throw .invalidRequestStructure(details: "fwem maxSessions must be in 1...64")
        }
        if let maxReads = maxReadsOverride, maxReads < 0 || maxReads > FWEMCheckpointConfig.maxReadBudget {
            throw .invalidRequestStructure(details: "fwem maxReads must be in 0...\(FWEMCheckpointConfig.maxReadBudget)")
        }
        if let answerReads = answerReadsOverride, answerReads < 0 || answerReads > FWEMCheckpointConfig.maxReadBudget {
            throw .invalidRequestStructure(details: "fwem answerReads must be in 0...\(FWEMCheckpointConfig.maxReadBudget)")
        }
        if let maxReads = maxReadsOverride, let answerReads = answerReadsOverride, maxReads > answerReads {
            throw .invalidRequestStructure(details: "fwem maxReads (\(maxReads)) cannot exceed answerReads (\(answerReads))")
        }
        return self
    }
}
