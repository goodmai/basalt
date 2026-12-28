public enum CPUEmbeddingFormat: String, Sendable, Codable, Equatable, CaseIterable {
    case bf16
    case f16
    case q4K
    case q8_0
    case affine4g64
    case affine3g64

    public var blockElements: Int {
        switch self {
        case .bf16, .f16: 1
        case .q4K: 256
        case .q8_0: 32
        case .affine4g64, .affine3g64: 64
        }
    }

    public var blockBytes: Int {
        switch self {
        case .bf16, .f16: 2
        case .q4K: 144
        case .q8_0: 34
        case .affine4g64: 36
        case .affine3g64: 28
        }
    }

    public var bitsPerWeight: Double {
        Double(blockBytes * 8) / Double(blockElements)
    }
}

public struct CPUEmbeddingTableSpec: Sendable, Codable, Equatable {
    public let vocabSize: Int
    public let hiddenSize: Int
    public let format: CPUEmbeddingFormat
    public let tieWordEmbeddings: Bool

    public init(
        vocabSize: Int,
        hiddenSize: Int,
        format: CPUEmbeddingFormat,
        tieWordEmbeddings: Bool = false
    ) {
        self.vocabSize = vocabSize
        self.hiddenSize = hiddenSize
        self.format = format
        self.tieWordEmbeddings = tieWordEmbeddings
    }

    public var rowBytes: Int64? {
        CPUEmbeddingOffloadPolicy.rowBytes(hiddenSize: hiddenSize, format: format)
    }

    public var tableBytes: Int64? {
        CPUEmbeddingOffloadPolicy.embeddingTableBytes(
            vocabSize: vocabSize,
            hiddenSize: hiddenSize,
            format: format
        )
    }
}

public struct CPUEmbeddingMemorySnapshot: Sendable, Codable, Equatable {
    public let recommendedWorkingSetBytes: Int64
    public let residentModelBytes: Int64
    public let drafterBytes: Int64
    public let kvAndScratchBytes: Int64

    public init(
        recommendedWorkingSetBytes: Int64,
        residentModelBytes: Int64,
        drafterBytes: Int64 = 0,
        kvAndScratchBytes: Int64 = 0
    ) {
        self.recommendedWorkingSetBytes = recommendedWorkingSetBytes
        self.residentModelBytes = residentModelBytes
        self.drafterBytes = drafterBytes
        self.kvAndScratchBytes = kvAndScratchBytes
    }

    public var activeWorkingSetBytes: Int64? {
        guard residentModelBytes >= 0, drafterBytes >= 0, kvAndScratchBytes >= 0 else { return nil }
        let (withDrafter, overflow1) = residentModelBytes.addingReportingOverflow(drafterBytes)
        guard !overflow1 else { return nil }
        let (total, overflow2) = withDrafter.addingReportingOverflow(kvAndScratchBytes)
        return overflow2 ? nil : total
    }

    public var currentHeadroomBytes: Int64? {
        guard recommendedWorkingSetBytes > 0, let active = activeWorkingSetBytes else { return nil }
        let (headroom, overflow) = recommendedWorkingSetBytes.subtractingReportingOverflow(active)
        return overflow ? nil : headroom
    }
}

public struct CPUEmbeddingOffloadThresholds: Sendable, Codable, Equatable {
    public static let defaultMinThresholdBytes: Int64 = 256 * 1_048_576
    public static let defaultTargetHeadroomBytes: Int64 = 1_536 * 1_048_576
    public static let standard = CPUEmbeddingOffloadThresholds()

    public let minThresholdBytes: Int64
    public let targetHeadroomBytes: Int64

    public init(
        minThresholdBytes: Int64 = defaultMinThresholdBytes,
        targetHeadroomBytes: Int64 = defaultTargetHeadroomBytes
    ) {
        self.minThresholdBytes = max(0, minThresholdBytes)
        self.targetHeadroomBytes = max(0, targetHeadroomBytes)
    }
}

public enum CPUEmbeddingOffloadRefusalReason: String, Sendable, Codable, Equatable, CaseIterable {
    case invalidTableGeometry
    case tiedWordEmbeddings
    case invalidMemoryBudget
    case belowMinimumSizeThreshold
    case sufficientHeadroom
}

public enum CPUEmbeddingOffloadDecision: Sendable, Codable, Equatable {
    case keepOnGPU(reason: CPUEmbeddingOffloadRefusalReason)
    case offloadToCPU(savedMetalBytes: Int64, projectedHeadroomBytes: Int64)

    public var shouldOffload: Bool {
        if case .offloadToCPU = self { return true }
        return false
    }

    public var savedMetalBytes: Int64 {
        switch self {
        case .keepOnGPU: 0
        case .offloadToCPU(let saved, _): saved
        }
    }
}

public enum CPUEmbeddingOffloadPolicy {
    public static func rowBytes(hiddenSize: Int, format: CPUEmbeddingFormat) -> Int64? {
        guard hiddenSize > 0, hiddenSize % format.blockElements == 0 else { return nil }
        let blocks = Int64(hiddenSize / format.blockElements)
        let (bytes, overflow) = blocks.multipliedReportingOverflow(by: Int64(format.blockBytes))
        return overflow ? nil : bytes
    }

    public static func embeddingTableBytes(
        vocabSize: Int,
        hiddenSize: Int,
        format: CPUEmbeddingFormat
    ) -> Int64? {
        guard vocabSize > 0, let perRow = rowBytes(hiddenSize: hiddenSize, format: format) else {
            return nil
        }
        let (total, overflow) = Int64(vocabSize).multipliedReportingOverflow(by: perRow)
        return overflow ? nil : total
    }

    public static func evaluate(
        table: CPUEmbeddingTableSpec,
        memory: CPUEmbeddingMemorySnapshot,
        thresholds: CPUEmbeddingOffloadThresholds = .standard
    ) -> CPUEmbeddingOffloadDecision {
        guard let embeddingBytes = embeddingTableBytes(
            vocabSize: table.vocabSize,
            hiddenSize: table.hiddenSize,
            format: table.format
        ) else {
            return .keepOnGPU(reason: .invalidTableGeometry)
        }
        if table.tieWordEmbeddings {
            return .keepOnGPU(reason: .tiedWordEmbeddings)
        }
        guard let headroom = memory.currentHeadroomBytes,
              memory.residentModelBytes >= embeddingBytes
        else {
            return .keepOnGPU(reason: .invalidMemoryBudget)
        }
        if embeddingBytes < thresholds.minThresholdBytes {
            return .keepOnGPU(reason: .belowMinimumSizeThreshold)
        }
        if headroom >= thresholds.targetHeadroomBytes {
            return .keepOnGPU(reason: .sufficientHeadroom)
        }
        let (projectedHeadroom, overflow) = headroom.addingReportingOverflow(embeddingBytes)
        guard !overflow else {
            return .keepOnGPU(reason: .invalidMemoryBudget)
        }
        return .offloadToCPU(
            savedMetalBytes: embeddingBytes,
            projectedHeadroomBytes: projectedHeadroom
        )
    }
}
