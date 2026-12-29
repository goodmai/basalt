import Foundation

public enum AppleGPUFamily: String, Sendable, Codable, Equatable, CaseIterable {
    case apple7
    case apple8
    case apple9
    case apple10
    case unknown

    public var familyTier: AppleGPUFamilyTier {
        switch self {
        case .apple7, .apple8: .preApple9
        case .apple9: .apple9
        case .apple10: .apple10OrNewer
        case .unknown: .unknown
        }
    }

    public var prefersNAX: Bool { self == .apple10 }

    public static func resolve(
        supportsApple7: Bool,
        supportsApple8: Bool,
        supportsApple9: Bool,
        supportsApple10: Bool
    ) -> AppleGPUFamily {
        if supportsApple10 { return .apple10 }
        if supportsApple9 { return .apple9 }
        if supportsApple8 { return .apple8 }
        if supportsApple7 { return .apple7 }
        return .unknown
    }
}

public enum Apple9GGUFQuantType: String, Sendable, Codable, Equatable, CaseIterable {
    case q4K = "Q4_K"
    case q8_0 = "Q8_0"
    case q6K = "Q6_K"
    case iq4XS = "IQ4_XS"
    case q4_0 = "Q4_0"

    public init?(ggmlType: GGMLType) {
        switch ggmlType {
        case .q4K: self = .q4K
        case .q8_0: self = .q8_0
        case .q6K: self = .q6K
        case .iq4XS: self = .iq4XS
        case .q4_0: self = .q4_0
        default: return nil
        }
    }

    public var ggmlType: GGMLType {
        switch self {
        case .q4K: .q4K
        case .q8_0: .q8_0
        case .q6K: .q6K
        case .iq4XS: .iq4XS
        case .q4_0: .q4_0
        }
    }

    public var blockElements: Int { ggmlType.block.elements }
    public var blockBytes: Int { ggmlType.block.bytes }
    public var subBlocksPerBlock: Int { blockElements / 32 }
}

public enum Apple9SGMatrixAccumulator: String, Sendable, Codable, Equatable, CaseIterable {
    case fp32
    case bf16

    public var activationElementBytes: Int { self == .fp32 ? 4 : 2 }
}

public enum Apple9SGMatrixTileRegime: String, Sendable, Codable, Equatable, CaseIterable {
    case decodeGEMV = "decode_gemv"
    case matrixRowsQMM = "matrix_rows_qmm"
    case prefillTiled = "prefill_tiled"

    public static func select(rows: Int) -> Apple9SGMatrixTileRegime {
        if rows <= 1 { return .decodeGEMV }
        if rows <= Apple9SGMatrixPlanCore.maxMatrixRowsQMM { return .matrixRowsQMM }
        return .prefillTiled
    }
}

public struct Apple9TileShape: Sendable, Codable, Equatable {
    public let tileM: Int
    public let tileN: Int
    public let tileK: Int

    public init(tileM: Int, tileN: Int, tileK: Int) {
        self.tileM = tileM; self.tileN = tileN; self.tileK = tileK
    }
}

public struct Apple9MetalGrid: Sendable, Codable, Equatable {
    public let gridX: Int
    public let gridY: Int
    public let splits: Int
    public let kGroups: Int
    public let groupsPerSplit: Int
    public let threadgroupSize: Int

    public var totalThreadgroups: Int {
        let (xy, ov1) = gridX.multipliedReportingOverflow(by: gridY)
        guard !ov1 else { return Int.max }
        let (xyz, ov2) = xy.multipliedReportingOverflow(by: splits)
        return ov2 ? Int.max : xyz
    }

    public init(
        gridX: Int, gridY: Int, splits: Int, kGroups: Int,
        groupsPerSplit: Int, threadgroupSize: Int = Apple9SGMatrixPlanCore.splitKThreadgroupSize
    ) {
        self.gridX = gridX; self.gridY = gridY; self.splits = splits
        self.kGroups = kGroups; self.groupsPerSplit = groupsPerSplit
        self.threadgroupSize = threadgroupSize
    }
}

public struct Apple9WeightStrideBounds: Sendable, Codable, Equatable {
    public let rowByteStride: UInt64
    public let matrixByteStride: UInt64
    public let totalWeightBytes: UInt64
    public let activationRowStride: UInt64
    public let outputRowStride: UInt64
    public let expertCount: Int

    public var requires64BitOffsets: Bool { totalWeightBytes > UInt64(UInt32.max) }

    public init(
        rowByteStride: UInt64, matrixByteStride: UInt64, totalWeightBytes: UInt64,
        activationRowStride: UInt64, outputRowStride: UInt64, expertCount: Int
    ) {
        self.rowByteStride = rowByteStride; self.matrixByteStride = matrixByteStride
        self.totalWeightBytes = totalWeightBytes; self.activationRowStride = activationRowStride
        self.outputRowStride = outputRowStride; self.expertCount = expertCount
    }

    public func expertByteOffset(expertIndex: Int) -> UInt64? {
        guard expertIndex >= 0, expertIndex < expertCount else { return nil }
        let (offset, overflow) = UInt64(expertIndex).multipliedReportingOverflow(by: matrixByteStride)
        guard !overflow, offset < totalWeightBytes || matrixByteStride == 0 else { return nil }
        return offset
    }

    public func rowByteOffset(expertIndex: Int, outputRow: Int) -> UInt64? {
        guard let base = expertByteOffset(expertIndex: expertIndex),
              outputRow >= 0, rowByteStride > 0
        else { return nil }
        let (rowOffset, ov1) = UInt64(outputRow).multipliedReportingOverflow(by: rowByteStride)
        guard !ov1, rowOffset < matrixByteStride else { return nil }
        let (total, ov2) = base.addingReportingOverflow(rowOffset)
        return ov2 ? nil : total
    }
}

public struct Apple9GGUFSplitKRequest: Sendable, Codable, Equatable {
    public let rows: Int
    public let inputSize: Int
    public let outputSize: Int
    public let quantType: Apple9GGUFQuantType
    public let gpuCores: Int
    public let gpuFamily: AppleGPUFamily
    public var accumulator: Apple9SGMatrixAccumulator
    public var expertCount: Int
    public var groupSizeOverride: Int?

    public init(
        rows: Int, inputSize: Int, outputSize: Int,
        quantType: Apple9GGUFQuantType, gpuCores: Int, gpuFamily: AppleGPUFamily
    ) {
        self.rows = rows; self.inputSize = inputSize; self.outputSize = outputSize
        self.quantType = quantType; self.gpuCores = gpuCores; self.gpuFamily = gpuFamily
        self.accumulator = .fp32; self.expertCount = 1; self.groupSizeOverride = nil
    }

    public func with(
        accumulator: Apple9SGMatrixAccumulator? = nil,
        expertCount: Int? = nil,
        groupSizeOverride: Int? = nil
    ) -> Apple9GGUFSplitKRequest {
        var copy = self
        if let accumulator { copy.accumulator = accumulator }
        if let expertCount { copy.expertCount = expertCount }
        if let groupSizeOverride { copy.groupSizeOverride = groupSizeOverride }
        return copy
    }
}

public struct Apple9SGMatrixSplitKPlan: Sendable, Codable, Equatable {
    public let quantType: Apple9GGUFQuantType
    public let accumulator: Apple9SGMatrixAccumulator
    public let regime: Apple9SGMatrixTileRegime
    public let tileShape: Apple9TileShape
    public let grid: Apple9MetalGrid
    public let strides: Apple9WeightStrideBounds

    public init(
        quantType: Apple9GGUFQuantType, accumulator: Apple9SGMatrixAccumulator,
        regime: Apple9SGMatrixTileRegime, tileShape: Apple9TileShape,
        grid: Apple9MetalGrid, strides: Apple9WeightStrideBounds
    ) {
        self.quantType = quantType; self.accumulator = accumulator; self.regime = regime
        self.tileShape = tileShape; self.grid = grid; self.strides = strides
    }
}

public enum Apple9SGMatrixFallbackReason: String, Sendable, Codable, Equatable, CaseIterable {
    case preApple9Family
    case unknownGPUFamily
    case unsupportedQuantType
    case invalidDimensions
    case unalignedInputColumns
    case invalidGroupSize
    case invalidGPUCores
    case invalidExpertCount
    case byteStrideOverflow
}

public enum Apple9SGMatrixDispatchOutcome: Sendable, Codable, Equatable {
    case apple9SplitK(Apple9SGMatrixSplitKPlan)
    case fallbackStock(Apple9SGMatrixFallbackReason)
    case naxPreferred

    public var splitKPlan: Apple9SGMatrixSplitKPlan? {
        if case .apple9SplitK(let plan) = self { return plan }
        return nil
    }

    public var isApple9SplitK: Bool {
        if case .apple9SplitK = self { return true }
        return false
    }

    public var isNAXPreferred: Bool {
        if case .naxPreferred = self { return true }
        return false
    }
}

extension Apple9SGMatrixPlanCore {
    public static let supportedGGUFTypes: Set<GGMLType> = [.q4K, .q8_0, .q6K, .iq4XS, .q4_0]
    public static let prefillTile = Apple9TileShape(tileM: 32, tileN: 64, tileK: 32)
    public static let maxMatrixRowsQMM = 32
    public static let splitKThreadgroupSize = 128

    public static func tileShape(for regime: Apple9SGMatrixTileRegime, rows: Int) -> Apple9TileShape {
        switch regime {
        case .decodeGEMV:
            return Apple9TileShape(tileM: 1, tileN: 64, tileK: 32)
        case .matrixRowsQMM:
            let mr = rows <= 8 ? 8 : (rows <= 16 ? 16 : 32)
            return Apple9TileShape(tileM: mr, tileN: 64, tileK: 32)
        case .prefillTiled:
            return prefillTile
        }
    }

    public static func selectGGUFSplits(kGroups: Int, gridX: Int, gridY: Int, gpuCores: Int) -> Int {
        guard kGroups > 0, gridX > 0, gridY > 0, gpuCores > 0 else { return 1 }
        let (baseTG, baseOv) = UInt64(gridX).multipliedReportingOverflow(by: UInt64(gridY))
        let (targetTG, targetOv) = UInt64(gpuCores).multipliedReportingOverflow(by: UInt64(targetThreadgroupsPerCore))
        guard !baseOv, !targetOv else { return 1 }

        var bestSplit = 1
        var bestDistance = UInt64.max
        for split in supportedSplits {
            if split > 1, kGroups / split < minGroupsPerSplit { continue }
            let (totalTG, ov) = baseTG.multipliedReportingOverflow(by: UInt64(split))
            guard !ov else { continue }
            let distance = totalTG >= targetTG ? (totalTG - targetTG) : (targetTG - totalTG)
            if distance < bestDistance {
                bestDistance = distance
                bestSplit = split
            }
        }
        return bestSplit
    }

    public static func planGGUFSplitK(
        ggmlType: GGMLType,
        request: Apple9GGUFSplitKRequest
    ) -> Apple9SGMatrixDispatchOutcome {
        guard let supported = Apple9GGUFQuantType(ggmlType: ggmlType) else {
            return .fallbackStock(.unsupportedQuantType)
        }
        let mapped = Apple9GGUFSplitKRequest(
            rows: request.rows, inputSize: request.inputSize, outputSize: request.outputSize,
            quantType: supported, gpuCores: request.gpuCores, gpuFamily: request.gpuFamily
        ).with(
            accumulator: request.accumulator,
            expertCount: request.expertCount,
            groupSizeOverride: request.groupSizeOverride
        )
        return planGGUFSplitK(mapped)
    }

    public static func planGGUFSplitK(_ request: Apple9GGUFSplitKRequest) -> Apple9SGMatrixDispatchOutcome {
        if let geometryError = validateGGUFGeometry(request) {
            return .fallbackStock(geometryError)
        }
        guard let strides = computeWeightStrideBounds(request) else {
            return .fallbackStock(.byteStrideOverflow)
        }
        switch request.gpuFamily {
        case .apple7, .apple8: return .fallbackStock(.preApple9Family)
        case .unknown: return .fallbackStock(.unknownGPUFamily)
        case .apple10: return .naxPreferred
        case .apple9: return buildApple9SplitKPlan(request, strides: strides)
        }
    }
}

private extension Apple9SGMatrixPlanCore {
    static func validateGGUFGeometry(_ request: Apple9GGUFSplitKRequest) -> Apple9SGMatrixFallbackReason? {
        guard request.rows > 0, request.inputSize > 0, request.outputSize > 0 else {
            return .invalidDimensions
        }
        guard request.gpuCores > 0 else { return .invalidGPUCores }
        guard request.expertCount > 0 else { return .invalidExpertCount }
        guard request.inputSize.isMultiple(of: request.quantType.blockElements) else {
            return .unalignedInputColumns
        }
        if let gs = request.groupSizeOverride {
            let allowed = gs == 32 || gs == 64 || gs == request.quantType.blockElements
            guard allowed, request.inputSize.isMultiple(of: gs) else { return .invalidGroupSize }
        }
        return nil
    }

    static func computeWeightStrideBounds(_ request: Apple9GGUFSplitKRequest) -> Apple9WeightStrideBounds? {
        let blocksPerRow = request.inputSize / request.quantType.blockElements
        let (rowBytes, ov1) = UInt64(blocksPerRow).multipliedReportingOverflow(by: UInt64(request.quantType.blockBytes))
        let (matrixBytes, ov2) = UInt64(request.outputSize).multipliedReportingOverflow(by: rowBytes)
        let (totalWeightBytes, ov3) = UInt64(request.expertCount).multipliedReportingOverflow(by: matrixBytes)
        let elemBytes = UInt64(request.accumulator.activationElementBytes)
        let (actStride, ov4) = UInt64(request.inputSize).multipliedReportingOverflow(by: elemBytes)
        let (outStride, ov5) = UInt64(request.outputSize).multipliedReportingOverflow(by: elemBytes)
        let (_, ov6) = UInt64(request.rows).multipliedReportingOverflow(by: actStride)
        let (_, ov7) = UInt64(request.rows).multipliedReportingOverflow(by: outStride)
        guard !ov1, !ov2, !ov3, !ov4, !ov5, !ov6, !ov7 else { return nil }
        return Apple9WeightStrideBounds(
            rowByteStride: rowBytes, matrixByteStride: matrixBytes, totalWeightBytes: totalWeightBytes,
            activationRowStride: actStride, outputRowStride: outStride, expertCount: request.expertCount
        )
    }

    static func buildApple9SplitKPlan(
        _ request: Apple9GGUFSplitKRequest,
        strides: Apple9WeightStrideBounds
    ) -> Apple9SGMatrixDispatchOutcome {
        let regime = Apple9SGMatrixTileRegime.select(rows: request.rows)
        let shape = tileShape(for: regime, rows: request.rows)
        let gridX = ((request.outputSize - 1) / shape.tileN) + 1
        let gridY = ((request.rows - 1) / shape.tileM) + 1
        let groupSize = request.groupSizeOverride ?? request.quantType.blockElements
        let kGroups = request.inputSize / groupSize
        let splits = selectGGUFSplits(kGroups: kGroups, gridX: gridX, gridY: gridY, gpuCores: request.gpuCores)
        let (xy, ov1) = gridX.multipliedReportingOverflow(by: gridY)
        let (_, ov2) = xy.multipliedReportingOverflow(by: splits)
        guard !ov1, !ov2 else { return .fallbackStock(.byteStrideOverflow) }
        let grid = Apple9MetalGrid(
            gridX: gridX, gridY: gridY, splits: splits, kGroups: kGroups,
            groupsPerSplit: kGroups / splits, threadgroupSize: splitKThreadgroupSize
        )
        return .apple9SplitK(
            Apple9SGMatrixSplitKPlan(
                quantType: request.quantType, accumulator: request.accumulator,
                regime: regime, tileShape: shape, grid: grid, strides: strides
            )
        )
    }
}

public enum CPUEmbedQuantFormat: String, Sendable, Codable, Equatable, CaseIterable {
    case bf16
    case f16
    case q8_0
    case q6K
    case q4K
    case iq4XS
    case q4_0

    public var ggmlType: GGMLType {
        switch self {
        case .bf16: .bf16
        case .f16: .f16
        case .q8_0: .q8_0
        case .q6K: .q6K
        case .q4K: .q4K
        case .iq4XS: .iq4XS
        case .q4_0: .q4_0
        }
    }

    public var blockElements: Int { ggmlType.block.elements }
    public var blockBytes: Int { ggmlType.block.bytes }
}

public struct CPUEmbedOffloadRequest: Sendable, Codable, Equatable {
    public let vocabSize: Int
    public let hiddenSize: Int
    public let format: CPUEmbedQuantFormat
    public let wiredLimitMB: Double
    public let backboneWithoutEmbedMB: Double
    public let drafterMB: Double
    public var kvAndScratchMB: Double
    public var tieWordEmbeddings: Bool
    public var tokensPerDecodeStep: Int
    public var maxDecodeOverheadMs: Double
    public var cpuGatherBandwidthGBPerSec: Double
    public var wiredCeilingFraction: Double

    public init(
        vocabSize: Int, hiddenSize: Int, format: CPUEmbedQuantFormat,
        wiredLimitMB: Double, backboneWithoutEmbedMB: Double, drafterMB: Double
    ) {
        self.vocabSize = vocabSize; self.hiddenSize = hiddenSize; self.format = format
        self.wiredLimitMB = wiredLimitMB; self.backboneWithoutEmbedMB = backboneWithoutEmbedMB
        self.drafterMB = drafterMB; self.kvAndScratchMB = 0; self.tieWordEmbeddings = false
        self.tokensPerDecodeStep = 1; self.maxDecodeOverheadMs = 0.5
        self.cpuGatherBandwidthGBPerSec = 40.0
        self.wiredCeilingFraction = CPUEmbedOffloadPolicy.maxWiredFraction
    }

    public func with(
        kvAndScratchMB: Double? = nil,
        tieWordEmbeddings: Bool? = nil,
        tokensPerDecodeStep: Int? = nil,
        maxDecodeOverheadMs: Double? = nil,
        cpuGatherBandwidthGBPerSec: Double? = nil,
        wiredCeilingFraction: Double? = nil
    ) -> CPUEmbedOffloadRequest {
        var copy = self
        if let kvAndScratchMB { copy.kvAndScratchMB = kvAndScratchMB }
        if let tieWordEmbeddings { copy.tieWordEmbeddings = tieWordEmbeddings }
        if let tokensPerDecodeStep { copy.tokensPerDecodeStep = tokensPerDecodeStep }
        if let maxDecodeOverheadMs { copy.maxDecodeOverheadMs = maxDecodeOverheadMs }
        if let cpuGatherBandwidthGBPerSec { copy.cpuGatherBandwidthGBPerSec = cpuGatherBandwidthGBPerSec }
        if let wiredCeilingFraction { copy.wiredCeilingFraction = wiredCeilingFraction }
        return copy
    }
}

public struct CPUEmbedOffloadAdmission: Sendable, Codable, Equatable {
    public let embedTableBytes: UInt64
    public let savedWiredMB: Double
    public let projectedWiredMB: Double
    public let wiredCeilingMB: Double
    public let estimatedDecodeOverheadMs: Double

    public init(
        embedTableBytes: UInt64, savedWiredMB: Double, projectedWiredMB: Double,
        wiredCeilingMB: Double, estimatedDecodeOverheadMs: Double
    ) {
        self.embedTableBytes = embedTableBytes; self.savedWiredMB = savedWiredMB
        self.projectedWiredMB = projectedWiredMB; self.wiredCeilingMB = wiredCeilingMB
        self.estimatedDecodeOverheadMs = estimatedDecodeOverheadMs
    }
}

public enum CPUEmbedOffloadRejectReason: String, Sendable, Codable, Equatable, CaseIterable {
    case invalidInput
    case tiedEmbeddingsHurtDecodeLatency
    case exceedsWiredCeilingEvenWithOffload
    case exceedsDecodeLatencyBudget
}

public enum CPUEmbedOffloadDecision: Sendable, Codable, Equatable {
    case keepOnGPU(usedWiredMB: Double, wiredCeilingMB: Double)
    case offloadToCPU(CPUEmbedOffloadAdmission)
    case reject(CPUEmbedOffloadRejectReason)

    public var shouldOffload: Bool {
        if case .offloadToCPU = self { return true }
        return false
    }

    public var isAdmitted: Bool {
        switch self {
        case .keepOnGPU, .offloadToCPU: true
        case .reject: false
        }
    }

    public var admission: CPUEmbedOffloadAdmission? {
        if case .offloadToCPU(let value) = self { return value }
        return nil
    }
}

public enum CPUEmbedOffloadPolicy {
    public static let maxWiredFraction: Double = IOGPUMemoryGuard.maxWiredFraction
    public static let bytesPerMiB: Double = 1_048_576.0

    public static func rowBytes(hiddenSize: Int, format: CPUEmbedQuantFormat) -> UInt64? {
        guard hiddenSize > 0, hiddenSize.isMultiple(of: format.blockElements) else { return nil }
        let blocks = UInt64(hiddenSize / format.blockElements)
        let (bytes, overflow) = blocks.multipliedReportingOverflow(by: UInt64(format.blockBytes))
        return overflow ? nil : bytes
    }

    public static func tableBytes(vocabSize: Int, hiddenSize: Int, format: CPUEmbedQuantFormat) -> UInt64? {
        guard vocabSize > 0, let perRow = rowBytes(hiddenSize: hiddenSize, format: format) else { return nil }
        let (total, overflow) = UInt64(vocabSize).multipliedReportingOverflow(by: perRow)
        return overflow ? nil : total
    }

    public static func evaluate(_ request: CPUEmbedOffloadRequest) -> CPUEmbedOffloadDecision {
        guard isValidRequest(request),
              let perRowBytes = rowBytes(hiddenSize: request.hiddenSize, format: request.format),
              let embedBytes = tableBytes(vocabSize: request.vocabSize, hiddenSize: request.hiddenSize, format: request.format)
        else { return .reject(.invalidInput) }

        let wiredCeilingMB = request.wiredLimitMB * min(maxWiredFraction, request.wiredCeilingFraction)
        let embedMB = Double(embedBytes) / bytesPerMiB
        let withoutEmbedMB = request.backboneWithoutEmbedMB + request.drafterMB + request.kvAndScratchMB
        let withEmbedMB = withoutEmbedMB + embedMB
        guard wiredCeilingMB.isFinite, withEmbedMB.isFinite else { return .reject(.invalidInput) }

        if withEmbedMB <= wiredCeilingMB {
            return .keepOnGPU(usedWiredMB: withEmbedMB, wiredCeilingMB: wiredCeilingMB)
        }
        if request.tieWordEmbeddings { return .reject(.tiedEmbeddingsHurtDecodeLatency) }
        if withoutEmbedMB > wiredCeilingMB { return .reject(.exceedsWiredCeilingEvenWithOffload) }
        let (stepBytes, ov) = perRowBytes.multipliedReportingOverflow(by: UInt64(request.tokensPerDecodeStep))
        guard !ov else { return .reject(.invalidInput) }
        let overheadMs = (Double(stepBytes) / (request.cpuGatherBandwidthGBPerSec * 1_000_000_000.0)) * 1_000.0
        if overheadMs > request.maxDecodeOverheadMs { return .reject(.exceedsDecodeLatencyBudget) }
        return .offloadToCPU(
            CPUEmbedOffloadAdmission(
                embedTableBytes: embedBytes, savedWiredMB: embedMB, projectedWiredMB: withoutEmbedMB,
                wiredCeilingMB: wiredCeilingMB, estimatedDecodeOverheadMs: overheadMs
            )
        )
    }

    private static func isValidRequest(_ request: CPUEmbedOffloadRequest) -> Bool {
        let positive = [request.wiredLimitMB, request.wiredCeilingFraction, request.cpuGatherBandwidthGBPerSec]
        let nonNegative = [request.backboneWithoutEmbedMB, request.drafterMB, request.kvAndScratchMB, request.maxDecodeOverheadMs]
        return positive.allSatisfy { $0.isFinite && $0 > 0 }
            && nonNegative.allSatisfy { $0.isFinite && $0 >= 0 }
            && request.tokensPerDecodeStep >= 1
    }
}
