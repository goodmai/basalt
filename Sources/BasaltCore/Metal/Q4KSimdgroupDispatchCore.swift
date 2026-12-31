import Foundation

public enum Q4KKernelVariant: String, Sendable, Codable, Equatable, CaseIterable {
    case decodeM1Scalar = "decode_m1_scalar"
    case decodeM1SimdgroupBF16 = "decode_m1_simdgroup_bf16"
    case batchedMatrixRowsQMM = "batched_matrix_rows_qmm"
    case fallbackDequantMatmul = "fallback_dequant_matmul"

    public var isFusedMetalKernel: Bool {
        self != .fallbackDequantMatmul
    }
}

public enum Q4KActivationPrecision: String, Sendable, Codable, Equatable, CaseIterable {
    case bfloat16 = "bf16"
    case float16 = "f16"
    case float32 = "f32"

    public var elementBytes: Int {
        self == .float32 ? 4 : 2
    }
}

public enum Q4KDispatchFallbackReason: String, Error, Sendable, Codable, Equatable, CaseIterable {
    case nonGPUDevice = "non_gpu_device"
    case invalidDimensions = "invalid_dimensions"
    case invalidExpertCount = "invalid_expert_count"
    case unalignedK = "unaligned_k"
    case rowsAboveQMMCeiling = "rows_above_qmm_ceiling"
    case byteOffsetOverflow = "byte_offset_overflow"
    case gridOverflow = "grid_overflow"
    case packedByteLengthMismatch = "packed_byte_length_mismatch"
    case unsupportedPrecision = "unsupported_precision"
}

public struct Q4KByteStrides: Sendable, Codable, Equatable {
    public let blocksPerRow: UInt64
    public let rowByteStride: UInt64
    public let matrixByteStride: UInt64
    public let totalWeightBytes: UInt64
    public let outputs: Int
    public let expertCount: Int

    public var requires64BitOffsets: Bool {
        totalWeightBytes > UInt64(UInt32.max)
    }

    public init(
        blocksPerRow: UInt64,
        rowByteStride: UInt64,
        matrixByteStride: UInt64,
        totalWeightBytes: UInt64,
        outputs: Int,
        expertCount: Int
    ) {
        self.blocksPerRow = blocksPerRow
        self.rowByteStride = rowByteStride
        self.matrixByteStride = matrixByteStride
        self.totalWeightBytes = totalWeightBytes
        self.outputs = outputs
        self.expertCount = expertCount
    }

    public func checkedExpertByteOffset(expertIndex: Int) -> UInt64? {
        guard expertIndex >= 0, expertIndex < expertCount else { return nil }
        let (offset, overflow) = UInt64(expertIndex).multipliedReportingOverflow(by: matrixByteStride)
        guard !overflow, matrixByteStride > 0, matrixByteStride <= totalWeightBytes,
              offset <= totalWeightBytes - matrixByteStride else { return nil }
        return offset
    }

    public func checkedBlockByteOffset(expertIndex: Int, outputRow: Int, blockIndex: Int) -> UInt64? {
        guard let expertBase = checkedExpertByteOffset(expertIndex: expertIndex),
              outputRow >= 0, outputRow < outputs,
              blockIndex >= 0, UInt64(blockIndex) < blocksPerRow
        else { return nil }
        let (rowOffset, ov1) = UInt64(outputRow).multipliedReportingOverflow(by: rowByteStride)
        let (blkOffset, ov2) = UInt64(blockIndex).multipliedReportingOverflow(by: UInt64(Q4KDispatchPolicy.blockBytes))
        let bytes = UInt64(Q4KDispatchPolicy.blockBytes)
        guard !ov1, !ov2, bytes <= rowByteStride, blkOffset <= rowByteStride - bytes,
              rowByteStride <= matrixByteStride, rowOffset <= matrixByteStride - rowByteStride else { return nil }
        let (inMatrix, ov3) = rowOffset.addingReportingOverflow(blkOffset)
        guard !ov3, inMatrix < matrixByteStride else { return nil }
        let (total, ov4) = expertBase.addingReportingOverflow(inMatrix)
        return (!ov4 && total < totalWeightBytes) ? total : nil
    }
}

public struct Q4KDispatchGrid: Sendable, Codable, Equatable {
    public let gridX: Int
    public let gridY: Int
    public let gridZ: Int
    public let threadgroupX: Int
    public let threadgroupY: Int
    public let rowTile: Int

    public var threadgroupSize: Int {
        Self.checkedProduct(threadgroupX, threadgroupY)
    }

    public var threadgroupMemoryBytes: Int {
        rowTile == 1 ? 0 : Self.checkedProduct(rowTile, Q4KDispatchPolicy.stagedRowStrideFloats * 4)
    }

    private static func checkedProduct(_ a: Int, _ b: Int) -> Int {
        let (size, overflow) = a.multipliedReportingOverflow(by: b)
        return a > 0 && b > 0 && !overflow ? size : .max
    }

    public init(
        gridX: Int,
        gridY: Int,
        gridZ: Int,
        threadgroupX: Int,
        threadgroupY: Int,
        rowTile: Int
    ) {
        self.gridX = gridX
        self.gridY = gridY
        self.gridZ = gridZ
        self.threadgroupX = threadgroupX
        self.threadgroupY = threadgroupY
        self.rowTile = rowTile
    }
}

public struct Q4KDispatchRequest: Sendable, Codable, Equatable {
    public let rows: Int
    public let outputs: Int
    public let columns: Int
    public let precision: Q4KActivationPrecision
    public let gpuFamily: AppleGPUFamily
    public let expertCount: Int
    public var isGPUAvailable: Bool

    public init(
        rows: Int,
        outputs: Int,
        columns: Int,
        precision: Q4KActivationPrecision = .bfloat16,
        gpuFamily: AppleGPUFamily = .apple9,
        expertCount: Int = 1
    ) {
        self.rows = rows
        self.outputs = outputs
        self.columns = columns
        self.precision = precision
        self.gpuFamily = gpuFamily
        self.expertCount = expertCount
        self.isGPUAvailable = true
    }

    public func withGPUAvailable(_ available: Bool) -> Q4KDispatchRequest {
        var copy = self
        copy.isGPUAvailable = available
        return copy
    }
}

public struct Q4KDispatchPlan: Sendable, Codable, Equatable {
    public let variant: Q4KKernelVariant
    public let rows: Int
    public let outputs: Int
    public let columns: Int
    public let strides: Q4KByteStrides
    public let grid: Q4KDispatchGrid

    public var requires64BitOffsets: Bool {
        strides.requires64BitOffsets
    }

    public var flops: UInt64? {
        let (mn, ov1) = UInt64(rows).multipliedReportingOverflow(by: UInt64(outputs))
        let (mnk, ov2) = mn.multipliedReportingOverflow(by: UInt64(columns))
        let (total, ov3) = mnk.multipliedReportingOverflow(by: 2)
        return (!ov1 && !ov2 && !ov3) ? total : nil
    }

    public init(
        variant: Q4KKernelVariant,
        rows: Int,
        outputs: Int,
        columns: Int,
        strides: Q4KByteStrides,
        grid: Q4KDispatchGrid
    ) {
        self.variant = variant
        self.rows = rows
        self.outputs = outputs
        self.columns = columns
        self.strides = strides
        self.grid = grid
    }
}

public struct Q4KDispatchDecision: Sendable, Codable, Equatable {
    public let variant: Q4KKernelVariant
    public let plan: Q4KDispatchPlan?
    public let fallbackReason: Q4KDispatchFallbackReason?

    public var isFallback: Bool {
        variant == .fallbackDequantMatmul
    }

    public init(
        variant: Q4KKernelVariant,
        plan: Q4KDispatchPlan? = nil,
        fallbackReason: Q4KDispatchFallbackReason? = nil
    ) {
        self.variant = variant
        self.plan = plan
        self.fallbackReason = fallbackReason
    }

    public static func fused(_ plan: Q4KDispatchPlan) -> Q4KDispatchDecision {
        Q4KDispatchDecision(variant: plan.variant, plan: plan, fallbackReason: nil)
    }

    public static func fallback(_ reason: Q4KDispatchFallbackReason) -> Q4KDispatchDecision {
        Q4KDispatchDecision(variant: .fallbackDequantMatmul, plan: nil, fallbackReason: reason)
    }
}

public enum Q4KDispatchPolicy: Sendable {
    public static let blockElements = 256
    public static let blockBytes = 144
    public static let maxMatrixRowsQMM = 32
    public static let maxThreadgroupThreads = 1024
    public static let maxThreadgroupMemoryBytes = 32_768
    public static let stagedRowStrideFloats = 260

    public static func select(_ request: Q4KDispatchRequest) -> Q4KDispatchDecision {
        if let reason = validateRequest(request) {
            return .fallback(reason)
        }
        guard let strides = computeStrides(request) else {
            return .fallback(.byteOffsetOverflow)
        }
        guard let grid = computeGrid(rows: request.rows, outputs: request.outputs) else {
            return .fallback(.gridOverflow)
        }
        let variant = resolveVariant(rows: request.rows, precision: request.precision, gpuFamily: request.gpuFamily)
        let plan = Q4KDispatchPlan(
            variant: variant,
            rows: request.rows,
            outputs: request.outputs,
            columns: request.columns,
            strides: strides,
            grid: grid
        )
        return .fused(plan)
    }

    private static func validateRequest(_ request: Q4KDispatchRequest) -> Q4KDispatchFallbackReason? {
        guard request.isGPUAvailable else { return .nonGPUDevice }
        guard request.rows > 0, request.outputs > 0, request.columns > 0 else { return .invalidDimensions }
        guard request.expertCount > 0 else { return .invalidExpertCount }
        guard request.columns.isMultiple(of: blockElements) else { return .unalignedK }
        guard request.rows <= maxMatrixRowsQMM else { return .rowsAboveQMMCeiling }
        return nil
    }

    private static func computeStrides(_ request: Q4KDispatchRequest) -> Q4KByteStrides? {
        let blocksPerRow = UInt64(request.columns / blockElements)
        let (rowBytes, ov1) = blocksPerRow.multipliedReportingOverflow(by: UInt64(blockBytes))
        let (matrixBytes, ov2) = UInt64(request.outputs).multipliedReportingOverflow(by: rowBytes)
        let (totalWeights, ov3) = UInt64(request.expertCount).multipliedReportingOverflow(by: matrixBytes)
        let elemBytes = UInt64(request.precision.elementBytes)
        let (actElems, ov4) = UInt64(request.rows).multipliedReportingOverflow(by: UInt64(request.columns))
        let (_, ov5) = actElems.multipliedReportingOverflow(by: elemBytes)
        let (outElems, ov6) = UInt64(request.rows).multipliedReportingOverflow(by: UInt64(request.outputs))
        let (_, ov7) = outElems.multipliedReportingOverflow(by: elemBytes)
        guard !ov1, !ov2, !ov3, !ov4, !ov5, !ov6, !ov7 else { return nil }
        return Q4KByteStrides(
            blocksPerRow: blocksPerRow,
            rowByteStride: rowBytes,
            matrixByteStride: matrixBytes,
            totalWeightBytes: totalWeights,
            outputs: request.outputs,
            expertCount: request.expertCount
        )
    }

    private static func computeGrid(rows: Int, outputs: Int) -> Q4KDispatchGrid? {
        guard rows <= Int(Int32.max), outputs <= Int(Int32.max) else { return nil }
        let nGroups = ((outputs - 1) / 16) + 1
        let (gridY, ovY) = nGroups.multipliedReportingOverflow(by: 4)
        guard !ovY, gridY <= Int(Int32.max) else { return nil }
        let rowTile = rows == 1 ? 1 : (rows <= 4 ? 4 : 8)
        let gridZ = rows == 1 ? 1 : (((rows - 1) / rowTile) + 1)
        let grid = Q4KDispatchGrid(
            gridX: 32,
            gridY: gridY,
            gridZ: gridZ,
            threadgroupX: 32,
            threadgroupY: 4,
            rowTile: rowTile
        )
        guard grid.threadgroupSize <= maxThreadgroupThreads,
              grid.threadgroupMemoryBytes <= maxThreadgroupMemoryBytes
        else { return nil }
        return grid
    }

    private static func resolveVariant(
        rows: Int,
        precision: Q4KActivationPrecision,
        gpuFamily: AppleGPUFamily
    ) -> Q4KKernelVariant {
        if rows > 1 { return .batchedMatrixRowsQMM }
        let isApple9Plus = gpuFamily == .apple9 || gpuFamily == .apple10
        return (isApple9Plus && precision == .bfloat16) ? .decodeM1SimdgroupBF16 : .decodeM1Scalar
    }
}

public struct GlimmerCPUEmbedTableSpec: Sendable, Codable, Equatable {
    public static let museGlimmer30BBF16 = GlimmerCPUEmbedTableSpec(
        vocabSize: 256_000,
        hiddenSize: 3_072,
        elementBytes: 2,
        tieWordEmbeddings: false
    )

    public let vocabSize: Int
    public let hiddenSize: Int
    public let elementBytes: Int
    public let tieWordEmbeddings: Bool

    public init(
        vocabSize: Int,
        hiddenSize: Int,
        elementBytes: Int = 2,
        tieWordEmbeddings: Bool = false
    ) {
        self.vocabSize = vocabSize
        self.hiddenSize = hiddenSize
        self.elementBytes = elementBytes
        self.tieWordEmbeddings = tieWordEmbeddings
    }
}

public struct GlimmerCPUEmbedSavings: Sendable, Codable, Equatable {
    public let embedTableBytes: UInt64
    public let rowBytes: UInt64
    public let wiredCeilingBytes: UInt64
    public let projectedWiredBytes: UInt64
    public let savedUMABytes: UInt64
    public let shouldOffload: Bool

    public var savedUMAMiB: Double {
        Double(savedUMABytes) / 1_048_576.0
    }

    public var savedUMAGiB: Double {
        Double(savedUMABytes) / 1_073_741_824.0
    }

    public init(
        embedTableBytes: UInt64,
        rowBytes: UInt64,
        wiredCeilingBytes: UInt64,
        projectedWiredBytes: UInt64,
        savedUMABytes: UInt64,
        shouldOffload: Bool
    ) {
        self.embedTableBytes = embedTableBytes
        self.rowBytes = rowBytes
        self.wiredCeilingBytes = wiredCeilingBytes
        self.projectedWiredBytes = projectedWiredBytes
        self.savedUMABytes = savedUMABytes
        self.shouldOffload = shouldOffload
    }
}

public enum GlimmerRowGatherError: Error, Sendable, Equatable {
    case invalidTableGeometry
    case byteOffsetOverflow
    case tokenOutOfBounds(position: Int, tokenId: Int, vocabSize: Int)
}

public struct GlimmerValidatedRowGather: Sendable, Equatable {
    public let rowBytes: UInt64
    public let rowByteOffsets: [UInt64]
    public let totalGatherBytes: UInt64

    public init(rowBytes: UInt64, rowByteOffsets: [UInt64], totalGatherBytes: UInt64) {
        self.rowBytes = rowBytes
        self.rowByteOffsets = rowByteOffsets
        self.totalGatherBytes = totalGatherBytes
    }
}

public enum GlimmerCPUEmbedOffloadPolicy: Sendable {
    public static let mac24GBTotalBytes: UInt64 = 24 * 1_073_741_824
    public static let maxWiredFraction: Double = IOGPUMemoryGuard.maxWiredFraction

    public static func rowBytes(hiddenSize: Int, elementBytes: Int = 2) -> UInt64? {
        guard hiddenSize > 0, elementBytes > 0 else { return nil }
        let (bytes, overflow) = UInt64(hiddenSize).multipliedReportingOverflow(by: UInt64(elementBytes))
        return overflow ? nil : bytes
    }

    public static func tableBytes(vocabSize: Int, hiddenSize: Int, elementBytes: Int = 2) -> UInt64? {
        guard vocabSize > 0, let perRow = rowBytes(hiddenSize: hiddenSize, elementBytes: elementBytes) else {
            return nil
        }
        let (total, overflow) = UInt64(vocabSize).multipliedReportingOverflow(by: perRow)
        return overflow ? nil : total
    }

    public static func evaluateUMASavings(
        table: GlimmerCPUEmbedTableSpec,
        totalUMABytes: UInt64,
        residentWithoutEmbedBytes: UInt64,
        wiredFraction: Double = maxWiredFraction
    ) -> GlimmerCPUEmbedSavings? {
        guard totalUMABytes > 0,
              wiredFraction.isFinite, wiredFraction > 0,
              let perRow = rowBytes(hiddenSize: table.hiddenSize, elementBytes: table.elementBytes),
              let embedBytes = tableBytes(
                  vocabSize: table.vocabSize,
                  hiddenSize: table.hiddenSize,
                  elementBytes: table.elementBytes
              )
        else { return nil }

        let ceiling = UInt64(Double(totalUMABytes) * min(maxWiredFraction, wiredFraction))
        let (withEmbed, overflow) = residentWithoutEmbedBytes.addingReportingOverflow(embedBytes)
        guard !overflow else { return nil }

        if withEmbed <= ceiling {
            return GlimmerCPUEmbedSavings(
                embedTableBytes: embedBytes,
                rowBytes: perRow,
                wiredCeilingBytes: ceiling,
                projectedWiredBytes: withEmbed,
                savedUMABytes: 0,
                shouldOffload: false
            )
        }
        guard !table.tieWordEmbeddings, residentWithoutEmbedBytes <= ceiling else { return nil }
        return GlimmerCPUEmbedSavings(
            embedTableBytes: embedBytes,
            rowBytes: perRow,
            wiredCeilingBytes: ceiling,
            projectedWiredBytes: residentWithoutEmbedBytes,
            savedUMABytes: embedBytes,
            shouldOffload: true
        )
    }

    public static func checkedRowByteOffset(tokenId: Int, vocabSize: Int, rowBytes: UInt64) -> UInt64? {
        guard vocabSize > 0, tokenId >= 0, tokenId < vocabSize, rowBytes > 0 else { return nil }
        let (offset, overflow) = UInt64(tokenId).multipliedReportingOverflow(by: rowBytes)
        return !overflow && offset <= UInt64.max - rowBytes ? offset : nil
    }

    public static func validateRowGather(
        tokenIds: [Int],
        vocabSize: Int,
        hiddenSize: Int,
        elementBytes: Int = 2
    ) -> Result<GlimmerValidatedRowGather, GlimmerRowGatherError> {
        guard vocabSize > 0, hiddenSize > 0, elementBytes > 0 else {
            return .failure(.invalidTableGeometry)
        }
        guard let perRow = rowBytes(hiddenSize: hiddenSize, elementBytes: elementBytes),
              tableBytes(vocabSize: vocabSize, hiddenSize: hiddenSize, elementBytes: elementBytes) != nil
        else { return .failure(.byteOffsetOverflow) }

        var offsets: [UInt64] = []
        offsets.reserveCapacity(tokenIds.count)
        for (position, tokenId) in tokenIds.enumerated() {
            guard tokenId >= 0, tokenId < vocabSize else {
                return .failure(.tokenOutOfBounds(position: position, tokenId: tokenId, vocabSize: vocabSize))
            }
            guard let byteOffset = checkedRowByteOffset(tokenId: tokenId, vocabSize: vocabSize, rowBytes: perRow) else {
                return .failure(.byteOffsetOverflow)
            }
            offsets.append(byteOffset)
        }
        let (totalBytes, overflow) = UInt64(tokenIds.count).multipliedReportingOverflow(by: perRow)
        guard !overflow else { return .failure(.byteOffsetOverflow) }
        return .success(GlimmerValidatedRowGather(rowBytes: perRow, rowByteOffsets: offsets, totalGatherBytes: totalBytes))
    }
}

public enum Q4KCPUReference: Sendable {
    public static let blockElements = Q4KDispatchPolicy.blockElements
    public static let blockBytes = Q4KDispatchPolicy.blockBytes

    public static func unpackScaleMin(
        subBlock: Int,
        block: [UInt8],
        offset: Int = 0
    ) -> (scale: UInt8, min: UInt8)? {
        guard (0 ..< 8).contains(subBlock), offset >= 0, offset <= block.count - blockBytes else {
            return nil
        }
        let sBase = offset + 4
        if subBlock < 4 {
            return (block[sBase + subBlock] & 63, block[sBase + subBlock + 4] & 63)
        }
        let lo = block[sBase + subBlock + 4]
        let scHi = (block[sBase + subBlock - 4] >> 6) << 4
        let mnHi = (block[sBase + subBlock] >> 6) << 4
        return ((lo & 15) | scHi, (lo >> 4) | mnHi)
    }

    public static func dequantizeBlock(_ bytes: [UInt8], offset: Int = 0) -> [Float]? {
        guard offset >= 0, offset <= bytes.count - blockBytes else { return nil }
        let dBits = UInt16(bytes[offset]) | (UInt16(bytes[offset + 1]) << 8)
        let dminBits = UInt16(bytes[offset + 2]) | (UInt16(bytes[offset + 3]) << 8)
        let d = Float(Float16(bitPattern: dBits))
        let dmin = Float(Float16(bitPattern: dminBits))
        var out = [Float](repeating: 0, count: blockElements)
        for group in 0 ..< 4 {
            guard let sm0 = unpackScaleMin(subBlock: 2 * group, block: bytes, offset: offset),
                  let sm1 = unpackScaleMin(subBlock: 2 * group + 1, block: bytes, offset: offset)
            else { return nil }
            let d0 = d * Float(sm0.scale)
            let m0 = dmin * Float(sm0.min)
            let d1 = d * Float(sm1.scale)
            let m1 = dmin * Float(sm1.min)
            let qBase = offset + 16 + group * 32
            let yBase = group * 64
            for lane in 0 ..< 32 {
                let packed = bytes[qBase + lane]
                out[yBase + lane] = d0 * Float(packed & 15) - m0
                out[yBase + 32 + lane] = d1 * Float(packed >> 4) - m1
            }
        }
        return out
    }

    public static func dequantizeMatrix(packedBytes: [UInt8], outputs: Int, columns: Int) -> [Float]? {
        guard outputs > 0, columns > 0, columns.isMultiple(of: blockElements) else { return nil }
        let blocksPerRow = columns / blockElements
        let (totalBlocks, ov1) = outputs.multipliedReportingOverflow(by: blocksPerRow)
        let (expectedBytes, ov2) = totalBlocks.multipliedReportingOverflow(by: blockBytes)
        let (totalWeights, ov3) = outputs.multipliedReportingOverflow(by: columns)
        guard !ov1, !ov2, !ov3, packedBytes.count == expectedBytes else { return nil }
        var dense: [Float] = []
        dense.reserveCapacity(totalWeights)
        for blockIdx in 0 ..< totalBlocks {
            guard let decoded = dequantizeBlock(packedBytes, offset: blockIdx * blockBytes) else { return nil }
            dense.append(contentsOf: decoded)
        }
        return dense
    }

    public static func matmul(
        activations: [Float],
        packedBytes: [UInt8],
        rows: Int,
        outputs: Int,
        columns: Int
    ) -> [Float]? {
        guard rows > 0, outputs > 0, columns > 0 else { return nil }
        let (actCount, ov1) = rows.multipliedReportingOverflow(by: columns)
        let (outCount, ov2) = rows.multipliedReportingOverflow(by: outputs)
        guard !ov1, !ov2, activations.count == actCount else { return nil }
        guard let weights = dequantizeMatrix(packedBytes: packedBytes, outputs: outputs, columns: columns) else {
            return nil
        }
        var result = [Float](repeating: 0, count: outCount)
        for row in 0 ..< rows {
            let aBase = row * columns
            let oBase = row * outputs
            for col in 0 ..< outputs {
                let wBase = col * columns
                var acc = 0.0
                for k in 0 ..< columns {
                    acc += Double(activations[aBase + k]) * Double(weights[wBase + k])
                }
                result[oBase + col] = Float(acc)
            }
        }
        return result
    }
}
