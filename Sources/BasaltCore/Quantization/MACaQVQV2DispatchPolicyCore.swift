import Foundation

public enum MACaQVQV2KernelPath: String, Sendable, Codable, Equatable, CaseIterable {
    case qmvThreadgroupLUT = "qmv_threadgroup_lut"
    case qmmSimdgroup8x8 = "qmm_simdgroup_8x8"
    case dequantFallback = "dequant_fallback"

    public var isNativeMetal: Bool {
        self != .dequantFallback
    }
}

public enum MACaQVQV2FallbackReason: String, Sendable, Codable, Equatable, CaseIterable {
    case trainingMode = "training_mode"
    case cpuDevice = "cpu_device"
    case envDisabled = "env_disabled"
    case legacyV1Layout = "unsupported_layout"
    case unsupportedGroupSize = "unsupported_group_size"
    case zeroRows = "zero_rows"
    case invalidOutputDim = "invalid_output_dim"
    case invalidInputDim = "invalid_input_dim"
    case unalignedColumns = "invalid_column_alignment"
    case unsupportedDType = "unsupported_dtype"
    case shapeMismatch = "shape_mismatch"
    case codebookShapeMismatch = "codebook_shape_mismatch"
    case offsetOverflow = "offset_overflow"
    case gridOverflow = "grid_overflow"
}

public enum MACaQVQV2RooflineRegime: String, Sendable, Codable, Equatable, CaseIterable {
    case bandwidthBoundQMV = "bandwidth_bound_qmv"
    case computeTiledQMM = "compute_tiled_qmm"
    case fallback = "fallback"
}

public enum MACaQVQV2WorkloadKind: Sendable, Codable, Equatable {
    case dense
    case gather(experts: Int, batch: Int)

    public var isGather: Bool {
        if case .gather = self { return true }
        return false
    }

    public var experts: Int {
        switch self {
        case .dense: 1
        case .gather(let experts, _): experts
        }
    }

    public var batch: Int {
        switch self {
        case .dense: 1
        case .gather(_, let batch): batch
        }
    }
}

public struct MACaQVQV2ExecutionContext: Sendable, Codable, Equatable {
    public var workload: MACaQVQV2WorkloadKind
    public var isGPU: Bool
    public var envDisabled: Bool
    public var training: Bool
    public var lutF32: Bool

    public init(
        workload: MACaQVQV2WorkloadKind = .dense,
        isGPU: Bool = true,
        envDisabled: Bool = false,
        training: Bool = false,
        lutF32: Bool = false
    ) {
        self.workload = workload
        self.isGPU = isGPU
        self.envDisabled = envDisabled
        self.training = training
        self.lutF32 = lutF32
    }
}

public struct MACaQVQV2DispatchRequest: Sendable, Codable, Equatable {
    public let layout: MACaQVQLayout
    public let rowsM: Int
    public let outDimN: Int
    public let inDimK: Int
    public let groupSize: Int
    public let context: MACaQVQV2ExecutionContext

    public init(
        layout: MACaQVQLayout,
        rowsM: Int,
        outDimN: Int,
        inDimK: Int,
        groupSize: Int = 64,
        context: MACaQVQV2ExecutionContext = MACaQVQV2ExecutionContext()
    ) {
        self.layout = layout
        self.rowsM = rowsM
        self.outDimN = outDimN
        self.inDimK = inDimK
        self.groupSize = groupSize
        self.context = context
    }
}

public struct MACaQVQV2TileGeometry: Sendable, Codable, Equatable {
    public let nTiles: Int
    public let mTiles: Int
    public let threadgroupSize: Int
    public let lutBytes: Int
    public let wordsPerRow: Int

    public static let zero = MACaQVQV2TileGeometry(
        nTiles: 0, mTiles: 0, threadgroupSize: 0, lutBytes: 0, wordsPerRow: 0
    )

    public init(
        nTiles: Int,
        mTiles: Int,
        threadgroupSize: Int,
        lutBytes: Int,
        wordsPerRow: Int
    ) {
        self.nTiles = nTiles
        self.mTiles = mTiles
        self.threadgroupSize = threadgroupSize
        self.lutBytes = lutBytes
        self.wordsPerRow = wordsPerRow
    }
}

public struct MACaQVQV2OffsetCheck: Sendable, Codable, Equatable {
    public let maxElementOffset: UInt64
    public let maxByteOffset: UInt64
    public let requires64BitOffsets: Bool
    public let uses64BitOffsets: Bool
    public let overflows64Bit: Bool

    public static let zero = MACaQVQV2OffsetCheck(
        maxElementOffset: 0,
        maxByteOffset: 0,
        requires64BitOffsets: false,
        uses64BitOffsets: true,
        overflows64Bit: false
    )

    public static let overflow = MACaQVQV2OffsetCheck(
        maxElementOffset: UInt64.max,
        maxByteOffset: UInt64.max,
        requires64BitOffsets: true,
        uses64BitOffsets: true,
        overflows64Bit: true
    )

    public init(
        maxElementOffset: UInt64,
        maxByteOffset: UInt64,
        requires64BitOffsets: Bool,
        uses64BitOffsets: Bool,
        overflows64Bit: Bool
    ) {
        self.maxElementOffset = maxElementOffset
        self.maxByteOffset = maxByteOffset
        self.requires64BitOffsets = requires64BitOffsets
        self.uses64BitOffsets = uses64BitOffsets
        self.overflows64Bit = overflows64Bit
    }
}

public struct MACaQVQV2DispatchDecision: Sendable, Codable, Equatable {
    public let path: MACaQVQV2KernelPath
    public let regime: MACaQVQV2RooflineRegime
    public let fallbackReason: MACaQVQV2FallbackReason?
    public let kernelName: String
    public let tiles: MACaQVQV2TileGeometry
    public let offsets: MACaQVQV2OffsetCheck

    public var isNativeMetal: Bool {
        path.isNativeMetal
    }

    public var uses64BitOffsets: Bool {
        offsets.uses64BitOffsets
    }

    public var nativeKernelStatus: String {
        if isNativeMetal {
            return "native:\(kernelName) path=\(path.rawValue) regime=\(regime.rawValue) "
                + "tiles=\(tiles.mTiles)x\(tiles.nTiles) lut_bytes=\(tiles.lutBytes) "
                + "offsets64=\(offsets.uses64BitOffsets) max_bytes=\(offsets.maxByteOffset)"
        }
        let reason = fallbackReason?.rawValue ?? "unknown"
        return "fallback:\(kernelName) path=\(path.rawValue) reason=\(reason) "
            + "offsets64=\(offsets.uses64BitOffsets)"
    }

    public init(
        path: MACaQVQV2KernelPath,
        regime: MACaQVQV2RooflineRegime,
        fallbackReason: MACaQVQV2FallbackReason?,
        kernelName: String,
        tiles: MACaQVQV2TileGeometry,
        offsets: MACaQVQV2OffsetCheck
    ) {
        self.path = path
        self.regime = regime
        self.fallbackReason = fallbackReason
        self.kernelName = kernelName
        self.tiles = tiles
        self.offsets = offsets
    }
}

public enum MACaQVQV2DispatchPolicy {
    public static let telemetryCategory = "macaq_vq_v2"
    public static let qmvKernelName = "basalt_vq_v2_qmv"
    public static let qmmKernelName = "basalt_vq_v2_qmm"
    public static let gatherQmvKernelName = "basalt_vq_v2_gather_qmv"
    public static let gatherQmmKernelName = "basalt_vq_v2_gather_qmm"
    public static let supportedGroupSizes: Set<Int> = [32, 64, 128]
    public static let qmvMaxRows = 7
    public static let tileM = 16
    public static let tileN = 16
    public static let qmvThreadgroupSize = 128
    public static let qmmThreadgroupSize = 64
    public static let qmmScratchBytes = (16 * 36 + 16 * 36 + 16 * 16) * 4
    public static let maxThreadgroupMemoryBytes = 32_768

    public static func decide(
        layout: MACaQVQLayout,
        rowsM: Int,
        outDimN: Int,
        inDimK: Int,
        groupSize: Int = 64,
        context: MACaQVQV2ExecutionContext = MACaQVQV2ExecutionContext()
    ) -> MACaQVQV2DispatchDecision {
        decide(
            MACaQVQV2DispatchRequest(
                layout: layout,
                rowsM: rowsM,
                outDimN: outDimN,
                inDimK: inDimK,
                groupSize: groupSize,
                context: context
            )
        )
    }

    public static func decide(_ request: MACaQVQV2DispatchRequest) -> MACaQVQV2DispatchDecision {
        if let reason = validateDimensions(request) ?? validateRuntime(request) {
            return makeFallback(request: request, reason: reason, offsets: .zero)
        }
        if let reason = validateAlignment(request) {
            return makeFallback(request: request, reason: reason, offsets: .zero)
        }
        guard let wordsPerRow = try? request.layout.physicalWordsPerRow(columns: request.inDimK) else {
            return makeFallback(request: request, reason: .offsetOverflow, offsets: .overflow)
        }
        let groups = request.inDimK / request.groupSize
        let cbStride = request.context.workload.isGather
            ? perExpertCodebookStride(for: request.layout)
            : 0
        let offsets = evaluateOffsets(
            request: request,
            wordsPerRow: wordsPerRow,
            groups: groups,
            cbStride: cbStride
        )
        guard !offsets.overflows64Bit else {
            return makeFallback(request: request, reason: .offsetOverflow, offsets: offsets)
        }
        guard let grid = validatedGrid(request) else {
            return makeFallback(request: request, reason: .gridOverflow, offsets: offsets)
        }
        return makeNativeDecision(
            request: request,
            wordsPerRow: wordsPerRow,
            nTiles: grid.nTiles,
            mTiles: grid.mTiles,
            offsets: offsets
        )
    }

    public static func evaluateOffsets(
        request: MACaQVQV2DispatchRequest,
        wordsPerRow: Int,
        groups: Int,
        cbStride: Int = 0
    ) -> MACaQVQV2OffsetCheck {
        let dims = [
            request.rowsM, request.outDimN, request.inDimK, wordsPerRow, groups,
            request.context.workload.experts, request.context.workload.batch, cbStride,
        ]
        let uMax = Int(UInt32.max)
        for dim in dims where dim < 0 || dim > uMax {
            return .overflow
        }
        let r = UInt64(request.rowsM)
        let n = UInt64(request.outDimN)
        let k = UInt64(request.inDimK)
        let w = UInt64(wordsPerRow)
        let g = UInt64(groups)
        let e = UInt64(request.context.workload.experts)
        let b = UInt64(request.context.workload.batch)
        guard let xElems = checkedMul3(b, r, k),
              let outElems = checkedMul3(b, r, n),
              let wElems = checkedMul3(e, n, w),
              let sElems = checkedMul3(e, n, g),
              let cbElems = checkedMul(e, UInt64(cbStride)) else {
            return .overflow
        }
        let maxElem = max(max(xElems, outElems), max(wElems, max(sElems, cbElems)))
        guard let maxBytes = checkedMul(maxElem, 4) else {
            return .overflow
        }
        return MACaQVQV2OffsetCheck(
            maxElementOffset: maxElem,
            maxByteOffset: maxBytes,
            requires64BitOffsets: maxBytes > UInt64(UInt32.max),
            uses64BitOffsets: true,
            overflows64Bit: false
        )
    }

    public static func lutBytes(for layout: MACaQVQLayout, lutF32: Bool) -> Int {
        let elemBytes = lutF32 ? 4 : 2
        let lut4Cap: Int
        let lut2Cap: Int
        switch layout {
        case .dim2U8:
            lut4Cap = 1
            lut2Cap = 256
        case .residual2x8, .sign4U9:
            lut4Cap = 512
            lut2Cap = 1
        case .singleU8, .sign4U8, .singleU16:
            lut4Cap = 256
            lut2Cap = 1
        }
        return lut4Cap * 4 * elemBytes + lut2Cap * 2 * elemBytes
    }

    public static func threadgroupMemoryBytes(
        for layout: MACaQVQLayout,
        path: MACaQVQV2KernelPath,
        lutF32: Bool
    ) -> Int {
        let lut = lutBytes(for: layout, lutF32: lutF32)
        switch path {
        case .qmvThreadgroupLUT: return lut
        case .qmmSimdgroup8x8: return lut + qmmScratchBytes
        case .dequantFallback: return 0
        }
    }

    public static func perExpertCodebookStride(for layout: MACaQVQLayout) -> Int {
        switch layout {
        case .singleU16: 0
        case .singleU8, .sign4U8: 1024
        case .residual2x8, .sign4U9: 2048
        case .dim2U8: 512
        }
    }
}

private extension MACaQVQV2DispatchPolicy {
    static func validateDimensions(_ request: MACaQVQV2DispatchRequest) -> MACaQVQV2FallbackReason? {
        if request.rowsM <= 0 { return .zeroRows }
        if request.outDimN <= 0 { return .invalidOutputDim }
        if request.inDimK <= 0 { return .invalidInputDim }
        if request.context.workload.experts <= 0 || request.context.workload.batch <= 0 {
            return .shapeMismatch
        }
        return nil
    }

    static func validateRuntime(_ request: MACaQVQV2DispatchRequest) -> MACaQVQV2FallbackReason? {
        if request.context.training { return .trainingMode }
        if !request.context.isGPU { return .cpuDevice }
        if request.context.envDisabled { return .envDisabled }
        if !request.layout.isV2 { return .legacyV1Layout }
        return nil
    }

    static func validateAlignment(_ request: MACaQVQV2DispatchRequest) -> MACaQVQV2FallbackReason? {
        guard supportedGroupSizes.contains(request.groupSize) else {
            return .unsupportedGroupSize
        }
        guard request.inDimK.isMultiple(of: request.groupSize),
              request.inDimK.isMultiple(of: request.layout.vectorDim) else {
            return .unalignedColumns
        }
        return nil
    }

    static func validatedGrid(_ request: MACaQVQV2DispatchRequest) -> (nTiles: Int, mTiles: Int)? {
        let nTiles = ((request.outDimN - 1) / tileN) + 1
        let mTiles = ((request.rowsM - 1) / tileM) + 1
        let batch = request.context.workload.batch
        let (zTiles, zOv) = batch.multipliedReportingOverflow(by: mTiles)
        guard nTiles <= Int(Int32.max),
              mTiles <= Int(Int32.max),
              batch <= Int(Int32.max),
              !zOv,
              zTiles <= Int(Int32.max) else {
            return nil
        }
        return (nTiles, mTiles)
    }

    static func makeNativeDecision(
        request: MACaQVQV2DispatchRequest,
        wordsPerRow: Int,
        nTiles: Int,
        mTiles: Int,
        offsets: MACaQVQV2OffsetCheck
    ) -> MACaQVQV2DispatchDecision {
        let isQMV = request.rowsM <= qmvMaxRows
        let isGather = request.context.workload.isGather
        let path: MACaQVQV2KernelPath = isQMV ? .qmvThreadgroupLUT : .qmmSimdgroup8x8
        let regime: MACaQVQV2RooflineRegime = isQMV ? .bandwidthBoundQMV : .computeTiledQMM
        let name: String = if isGather {
            isQMV ? gatherQmvKernelName : gatherQmmKernelName
        } else {
            isQMV ? qmvKernelName : qmmKernelName
        }
        let tiles = MACaQVQV2TileGeometry(
            nTiles: nTiles,
            mTiles: mTiles,
            threadgroupSize: isQMV ? qmvThreadgroupSize : qmmThreadgroupSize,
            lutBytes: lutBytes(for: request.layout, lutF32: request.context.lutF32),
            wordsPerRow: wordsPerRow
        )
        return MACaQVQV2DispatchDecision(
            path: path,
            regime: regime,
            fallbackReason: nil,
            kernelName: name,
            tiles: tiles,
            offsets: offsets
        )
    }

    static func makeFallback(
        request: MACaQVQV2DispatchRequest,
        reason: MACaQVQV2FallbackReason,
        offsets: MACaQVQV2OffsetCheck
    ) -> MACaQVQV2DispatchDecision {
        let isQMV = request.rowsM <= qmvMaxRows
        let name: String = if request.context.workload.isGather {
            isQMV ? gatherQmvKernelName : gatherQmmKernelName
        } else {
            isQMV ? qmvKernelName : qmmKernelName
        }
        return MACaQVQV2DispatchDecision(
            path: .dequantFallback,
            regime: .fallback,
            fallbackReason: reason,
            kernelName: name,
            tiles: .zero,
            offsets: offsets
        )
    }

    static func checkedMul(_ a: UInt64, _ b: UInt64) -> UInt64? {
        let (product, overflow) = a.multipliedReportingOverflow(by: b)
        return overflow ? nil : product
    }

    static func checkedMul3(_ a: UInt64, _ b: UInt64, _ c: UInt64) -> UInt64? {
        guard let ab = checkedMul(a, b) else { return nil }
        return checkedMul(ab, c)
    }
}
