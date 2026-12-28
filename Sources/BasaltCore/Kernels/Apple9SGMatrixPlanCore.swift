public enum AppleGPUFamilyTier: String, Sendable, Codable, Equatable, CaseIterable {
    case preApple9
    case apple9
    case apple10OrNewer
    case unknown

    public static func resolve(supportsApple9: Bool, supportsApple10: Bool) -> AppleGPUFamilyTier {
        if supportsApple10 { return .apple10OrNewer }
        if supportsApple9 { return .apple9 }
        return .preApple9
    }
}

public enum Apple9SGMatrixEpilogue: String, Sendable, Codable, Equatable, CaseIterable {
    case affine
    case residual
    case gateUp

    public var tileN: Int {
        switch self {
        case .gateUp: 32
        case .affine, .residual: 64
        }
    }

    public var partialChannels: Int {
        switch self {
        case .gateUp: 2
        case .affine, .residual: 1
        }
    }
}

public struct Apple9SGMatrixRequest: Sendable, Codable, Equatable {
    public let rows: Int
    public let inputSize: Int
    public let outputSize: Int
    public let groupSize: Int
    public let gpuCores: Int
    public let gpuFamily: AppleGPUFamilyTier
    public var epilogue: Apple9SGMatrixEpilogue
    public var isBFloat16: Bool

    public init(
        rows: Int,
        inputSize: Int,
        outputSize: Int,
        groupSize: Int = 64,
        gpuCores: Int,
        gpuFamily: AppleGPUFamilyTier
    ) {
        self.rows = rows
        self.inputSize = inputSize
        self.outputSize = outputSize
        self.groupSize = groupSize
        self.gpuCores = gpuCores
        self.gpuFamily = gpuFamily
        self.epilogue = .affine
        self.isBFloat16 = false
    }

    public func with(
        epilogue: Apple9SGMatrixEpilogue? = nil,
        isBFloat16: Bool? = nil
    ) -> Apple9SGMatrixRequest {
        var copy = self
        if let epilogue { copy.epilogue = epilogue }
        if let isBFloat16 { copy.isBFloat16 = isBFloat16 }
        return copy
    }
}

public struct Apple9SGMatrixScratchLayout: Sendable, Codable, Equatable {
    public let activationTableBytes: Int64
    public let rowSumBytes: Int64
    public let partialReductionBytes: Int64
    public let atomicCounterBytes: Int64
    public let totalBytes: Int64

    public init(
        activationTableBytes: Int64,
        rowSumBytes: Int64,
        partialReductionBytes: Int64,
        atomicCounterBytes: Int64,
        totalBytes: Int64
    ) {
        self.activationTableBytes = activationTableBytes
        self.rowSumBytes = rowSumBytes
        self.partialReductionBytes = partialReductionBytes
        self.atomicCounterBytes = atomicCounterBytes
        self.totalBytes = totalBytes
    }
}

public struct Apple9SGMatrixPlan: Sendable, Codable, Equatable {
    public let splits: Int
    public let tileN: Int
    public let columnTiles: Int
    public let groupsPerSplit: Int
    public let totalThreadgroups: Int
    public let scratchBytes: Int64
    public let usesWidePlainFallback: Bool

    public init(
        splits: Int,
        tileN: Int,
        columnTiles: Int,
        groupsPerSplit: Int,
        scratchBytes: Int64,
        usesWidePlainFallback: Bool = false
    ) {
        self.splits = splits
        self.tileN = tileN
        self.columnTiles = columnTiles
        self.groupsPerSplit = groupsPerSplit
        let (total, overflow) = columnTiles.multipliedReportingOverflow(by: splits)
        self.totalThreadgroups = overflow ? Int.max : total
        self.scratchBytes = scratchBytes
        self.usesWidePlainFallback = usesWidePlainFallback
    }
}

public enum Apple9SGMatrixUnsupportedReason: String, Sendable, Codable, Equatable, CaseIterable {
    case preApple9Family
    case apple10OrNewerUsesNAX
    case unknownGPUFamily
    case rowsOutOfRange
    case unsupportedGroupSize
    case inputSizeNotPositiveOrUnaligned
    case outputSizeNotPositive
    case gpuCoresNotPositive
    case geometryOverflow
}

public enum Apple9SGMatrixDecision: Sendable, Codable, Equatable {
    case supported(Apple9SGMatrixPlan)
    case unsupported(Apple9SGMatrixUnsupportedReason)

    public var plan: Apple9SGMatrixPlan? {
        if case .supported(let plan) = self { return plan }
        return nil
    }

    public var isSupported: Bool {
        if case .supported = self { return true }
        return false
    }
}

public enum Apple9SGMatrixPlanCore {
    public static let minRows = 1
    public static let maxRows = 8
    public static let minGroupsPerSplit = 12
    public static let targetThreadgroupsPerCore = 16
    public static let supportedSplits: [Int] = [1, 2, 4, 8]
    public static let scratchAlignmentBytes: Int64 = 256
    public static let simdgroupRowTile = 8

    public static func plan(_ request: Apple9SGMatrixRequest) -> Apple9SGMatrixDecision {
        if let reason = validate(request) {
            return .unsupported(reason)
        }
        let tileN = request.epilogue.tileN
        let columnTiles = ((request.outputSize - 1) / tileN) + 1
        let groups = request.inputSize / request.groupSize
        let (targetThreadgroups, targetOverflow) = Int64(request.gpuCores)
            .multipliedReportingOverflow(by: Int64(targetThreadgroupsPerCore))
        guard !targetOverflow else { return .unsupported(.geometryOverflow) }

        let splits = selectSplits(
            groups: groups,
            columnTiles: columnTiles,
            targetThreadgroups: targetThreadgroups
        )
        let (_, totalOverflow) = columnTiles.multipliedReportingOverflow(by: splits)
        guard !totalOverflow else { return .unsupported(.geometryOverflow) }
        guard let scratch = scratchLayout(for: request, splits: splits, columnTiles: columnTiles) else {
            return .unsupported(.geometryOverflow)
        }

        let widePlainFallback = request.rows == 1
            && request.epilogue == .affine
            && splits == 1
            && Int64(columnTiles) >= targetThreadgroups

        return .supported(
            Apple9SGMatrixPlan(
                splits: splits,
                tileN: tileN,
                columnTiles: columnTiles,
                groupsPerSplit: groups / splits,
                scratchBytes: scratch.totalBytes,
                usesWidePlainFallback: widePlainFallback
            )
        )
    }

    public static func scratchLayout(
        for request: Apple9SGMatrixRequest,
        splits: Int,
        columnTiles: Int
    ) -> Apple9SGMatrixScratchLayout? {
        guard request.rows > 0,
              request.inputSize > 0,
              request.outputSize > 0,
              request.groupSize > 0,
              request.inputSize % request.groupSize == 0,
              splits >= 1,
              columnTiles >= 1
        else { return nil }

        let groups = request.inputSize / request.groupSize
        let activationElementBytes: Int64 = request.isBFloat16 ? 4 : 2
        guard let rawActivation = checkedMul(
            checkedMul(Int64(simdgroupRowTile), Int64(request.inputSize)),
            activationElementBytes
        ),
              let activationBytes = alignUp(rawActivation, to: scratchAlignmentBytes),
              let rawRowSums = checkedMul(checkedMul(Int64(request.rows), Int64(groups)), 4),
              let rowSumBytes = alignUp(rawRowSums, to: scratchAlignmentBytes)
        else { return nil }

        let partialBytes: Int64
        let atomicBytes: Int64
        if splits > 1 {
            let partialPerRow = checkedMul(
                checkedMul(Int64(splits), Int64(request.epilogue.partialChannels)),
                Int64(request.rows)
            )
            guard let rawPartial = checkedMul(checkedMul(partialPerRow, Int64(request.outputSize)), 4),
                  let alignedPartial = alignUp(rawPartial, to: scratchAlignmentBytes),
                  let rawAtomics = checkedMul(Int64(columnTiles), 4),
                  let alignedAtomics = alignUp(rawAtomics, to: scratchAlignmentBytes)
            else { return nil }
            partialBytes = alignedPartial
            atomicBytes = alignedAtomics
        } else {
            partialBytes = 0
            atomicBytes = 0
        }

        let baseBytes = checkedAdd(activationBytes, rowSumBytes)
        guard let totalBytes = checkedAdd(checkedAdd(baseBytes, partialBytes), atomicBytes) else {
            return nil
        }
        return Apple9SGMatrixScratchLayout(
            activationTableBytes: activationBytes,
            rowSumBytes: rowSumBytes,
            partialReductionBytes: partialBytes,
            atomicCounterBytes: atomicBytes,
            totalBytes: totalBytes
        )
    }

    private static func validateFamily(_ family: AppleGPUFamilyTier) -> Apple9SGMatrixUnsupportedReason? {
        switch family {
        case .apple9: nil
        case .preApple9: .preApple9Family
        case .apple10OrNewer: .apple10OrNewerUsesNAX
        case .unknown: .unknownGPUFamily
        }
    }

    private static func validate(_ request: Apple9SGMatrixRequest) -> Apple9SGMatrixUnsupportedReason? {
        if let familyReason = validateFamily(request.gpuFamily) { return familyReason }
        guard (minRows ... maxRows).contains(request.rows) else { return .rowsOutOfRange }
        guard request.groupSize == 32 || request.groupSize == 64 else { return .unsupportedGroupSize }
        guard request.inputSize > 0, request.inputSize % request.groupSize == 0 else {
            return .inputSizeNotPositiveOrUnaligned
        }
        guard request.outputSize > 0 else { return .outputSizeNotPositive }
        guard request.gpuCores > 0 else { return .gpuCoresNotPositive }
        return nil
    }

    private static func selectSplits(
        groups: Int,
        columnTiles: Int,
        targetThreadgroups: Int64
    ) -> Int {
        var bestSplit = 1
        var bestDistance = Int64.max
        for split in supportedSplits {
            if split > 1 {
                guard groups % split == 0, groups / split >= minGroupsPerSplit else { continue }
            }
            let (totalTG, overflow) = Int64(columnTiles).multipliedReportingOverflow(by: Int64(split))
            guard !overflow else { continue }
            let distance = totalTG >= targetThreadgroups
                ? totalTG - targetThreadgroups
                : targetThreadgroups - totalTG
            if distance < bestDistance {
                bestDistance = distance
                bestSplit = split
            }
        }
        return bestSplit
    }

    private static func alignUp(_ value: Int64, to alignment: Int64) -> Int64? {
        guard value >= 0, alignment > 0 else { return nil }
        if value == 0 { return 0 }
        let (padded, overflow) = value.addingReportingOverflow(alignment - 1)
        guard !overflow else { return nil }
        return (padded / alignment) * alignment
    }

    private static func checkedMul(_ lhs: Int64?, _ rhs: Int64) -> Int64? {
        guard let lhs, lhs >= 0, rhs >= 0 else { return nil }
        let (product, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        return overflow ? nil : product
    }

    private static func checkedAdd(_ lhs: Int64?, _ rhs: Int64) -> Int64? {
        guard let lhs, lhs >= 0, rhs >= 0 else { return nil }
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        return overflow ? nil : sum
    }
}
