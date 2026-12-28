import BasaltCore
import Foundation
import MLX

public enum MuseGlimmerQ4KRejectionReason: String, Error, Sendable, Equatable {
    case disabledByGate = "disabled_by_gate"
    case nonGPUDevice = "non_gpu_device"
    case unsupportedDType = "unsupported_dtype"
    case invalidActivationRank = "invalid_activation_rank"
    case rowsOutOfRange = "rows_out_of_range"
    case invalidKDimension = "invalid_k_dimension"
    case invalidWeightLayout = "invalid_weight_layout"
    case packedByteLengthMismatch = "packed_byte_length_mismatch"
}

public struct MuseGlimmerQ4KValidatedShape: Sendable, Equatable {
    public let rows: Int
    public let outputs: Int
    public let columns: Int
    public let blocksPerRow: Int
    public let rowBytes: Int
    public let outputShape: [Int]

    public var expectedPackedBytes: Int { outputs * rowBytes }
}

public struct MuseGlimmerQ4KMatrixRowsConfig: Sendable, Codable, Equatable {
    public static let standard = MuseGlimmerQ4KMatrixRowsConfig(enableQ4KMatrixRowsQMM: false)

    public let enableQ4KMatrixRowsQMM: Bool

    enum CodingKeys: String, CodingKey {
        case enableQ4KMatrixRowsQMM = "enable_q4k_matrix_rows_qmm"
    }

    public init(enableQ4KMatrixRowsQMM: Bool = false) {
        self.enableQ4KMatrixRowsQMM = enableQ4KMatrixRowsQMM
    }
}

public enum MuseGlimmerQ4KMatrixRowsMetal {
    public static let blockElements = 256
    public static let blockBytes = 144
    public static let minRows = 1
    public static let maxRows = 32
    public static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    public static let gemvKernelStatusName = "mg_q4k_matrix_rows_gemv"
    public static let kernelStatusName = "mg_q4k_matrix_rows_qmm"

    @TaskLocal public static var enableQ4KMatrixRowsQMM: Bool = false

    public static func validate(
        _ x: MLXArray,
        packedWeights: MLXArray,
        outputs: Int? = nil,
        enableQ4KMatrixRowsQMM: Bool? = nil
    ) -> Result<MuseGlimmerQ4KValidatedShape, MuseGlimmerQ4KRejectionReason> {
        let enabled = enableQ4KMatrixRowsQMM ?? Self.enableQ4KMatrixRowsQMM
        guard enabled else { return .failure(.disabledByGate) }
        guard Device.defaultDevice() == .gpu else { return .failure(.nonGPUDevice) }
        guard supportedDTypes.contains(x.dtype) else { return .failure(.unsupportedDType) }
        return validateGeometry(x, packedWeights: packedWeights, outputs: outputs, enforceRowLimit: true)
    }

    public static func dispatch(
        _ x: MLXArray,
        packedWeights: MLXArray,
        outputs: Int? = nil,
        enableQ4KMatrixRowsQMM: Bool? = nil
    ) -> MLXArray? {
        switch validate(
            x,
            packedWeights: packedWeights,
            outputs: outputs,
            enableQ4KMatrixRowsQMM: enableQ4KMatrixRowsQMM
        ) {
        case .failure:
            MuseGlimmerKernelTelemetry.record { $0.fallbackHits += 1 }
            return nil
        case .success(let spec):
            let xClean = contiguous(x.reshaped(spec.rows, spec.columns))
            let wClean = contiguous(packedWeights.reshaped(spec.outputs, spec.rowBytes))
            let meta = makeMeta(spec)
            let out: MLXArray
            if spec.rows == 1 {
                out = runGEMV(xClean, packed: wClean, meta: meta, spec: spec)
                MuseGlimmerKernelTelemetry.recordNativeHit(gemvKernelStatusName) { $0.q4KMatrixRowsHits += 1 }
            } else {
                out = runMatrixQMM(xClean, packed: wClean, meta: meta, spec: spec)
                MuseGlimmerKernelTelemetry.recordNativeHit(kernelStatusName) { $0.q4KMatrixRowsHits += 1 }
            }
            return out.reshaped(spec.outputShape)
        }
    }

    public static func linear(
        _ x: MLXArray,
        packedWeights: MLXArray,
        outputs: Int? = nil,
        enableQ4KMatrixRowsQMM: Bool? = nil
    ) -> MLXArray? {
        if let fast = dispatch(
            x,
            packedWeights: packedWeights,
            outputs: outputs,
            enableQ4KMatrixRowsQMM: enableQ4KMatrixRowsQMM
        ) {
            return fast
        }
        return referenceMatmul(x, packedWeights: packedWeights, outputs: outputs)
    }
}

extension MuseGlimmerQ4KMatrixRowsMetal {
    public static func dequantizeQ4KCPU(
        packedWeights: MLXArray,
        outputs: Int,
        columns: Int
    ) -> MLXArray? {
        guard outputs > 0, columns > 0, columns.isMultiple(of: blockElements),
              packedWeights.dtype == .uint8,
              let layout = expectedByteLayout(outputs: outputs, columns: columns),
              packedWeights.size == layout.totalBytes
        else { return nil }
        let (totalWeights, countOverflow) = outputs.multipliedReportingOverflow(by: columns)
        guard !countOverflow, totalWeights > 0 else { return nil }
        let bytes = contiguous(packedWeights).asArray(UInt8.self)
        guard bytes.count == layout.totalBytes else { return nil }
        let floats = GGUFDequant.floats(bytes.span.bytes, type: .q4K, count: totalWeights)
        return MLXArray(floats, [outputs, columns])
    }

    public static func referenceMatmul(
        _ x: MLXArray,
        packedWeights: MLXArray,
        outputs: Int? = nil
    ) -> MLXArray? {
        guard supportedDTypes.contains(x.dtype) else { return nil }
        guard case .success(let spec) = validateGeometry(
            x,
            packedWeights: packedWeights,
            outputs: outputs,
            enforceRowLimit: false
        ) else { return nil }
        guard let dense = dequantizeQ4KCPU(
            packedWeights: packedWeights,
            outputs: spec.outputs,
            columns: spec.columns
        ) else { return nil }
        let x2d = x.reshaped(spec.rows, spec.columns).asType(.float32)
        let prod = MLX.matmul(x2d, dense.T)
        return narrowToDType(prod, dtype: x.dtype).reshaped(spec.outputShape)
    }

    private static func narrowToDType(_ value: MLXArray, dtype: DType) -> MLXArray {
        if dtype == .float16 {
            return clip(value, min: Float(-65504.0), max: Float(65504.0)).asType(.float16)
        }
        return value.asType(dtype)
    }
}

extension MuseGlimmerQ4KMatrixRowsMetal {
    private static func validateGeometry(
        _ x: MLXArray,
        packedWeights: MLXArray,
        outputs: Int?,
        enforceRowLimit: Bool
    ) -> Result<MuseGlimmerQ4KValidatedShape, MuseGlimmerQ4KRejectionReason> {
        guard x.ndim >= 1 else { return .failure(.invalidActivationRank) }
        let columns = x.dim(-1)
        guard columns > 0, columns.isMultiple(of: blockElements), columns <= Int(UInt32.max) else {
            return .failure(.invalidKDimension)
        }
        let rows = x.ndim == 1 ? (x.size > 0 ? 1 : 0) : x.size / columns
        guard rows > 0, rows <= Int(UInt32.max), (!enforceRowLimit || rows <= maxRows) else {
            return .failure(.rowsOutOfRange)
        }
        return validateWeights(x: x, packedWeights: packedWeights, outputs: outputs, rows: rows, columns: columns)
    }

    private static func validateWeights(
        x: MLXArray,
        packedWeights: MLXArray,
        outputs: Int?,
        rows: Int,
        columns: Int
    ) -> Result<MuseGlimmerQ4KValidatedShape, MuseGlimmerQ4KRejectionReason> {
        guard packedWeights.dtype == .uint8 else { return .failure(.invalidWeightLayout) }
        let resolvedOutputs: Int
        if packedWeights.ndim == 2 {
            let weightRows = packedWeights.dim(0)
            if let outputs, outputs != weightRows { return .failure(.invalidWeightLayout) }
            resolvedOutputs = weightRows
        } else if packedWeights.ndim == 1 {
            guard let outputs else { return .failure(.invalidWeightLayout) }
            resolvedOutputs = outputs
        } else {
            return .failure(.invalidWeightLayout)
        }
        guard resolvedOutputs > 0,
              resolvedOutputs <= Int(UInt32.max),
              (resolvedOutputs + 31) / 32 <= Int(Int32.max) / 128
        else { return .failure(.invalidWeightLayout) }
        guard let layout = expectedByteLayout(outputs: resolvedOutputs, columns: columns) else {
            return .failure(.packedByteLengthMismatch)
        }
        if packedWeights.ndim == 2 && packedWeights.dim(1) != layout.rowBytes {
            return .failure(.packedByteLengthMismatch)
        }
        guard packedWeights.size == layout.totalBytes else {
            return .failure(.packedByteLengthMismatch)
        }
        let leading = x.ndim == 1 ? [] : Array(x.shape.dropLast())
        return .success(MuseGlimmerQ4KValidatedShape(
            rows: rows,
            outputs: resolvedOutputs,
            columns: columns,
            blocksPerRow: layout.blocksPerRow,
            rowBytes: layout.rowBytes,
            outputShape: leading + [resolvedOutputs]
        ))
    }

    private static func expectedByteLayout(
        outputs: Int,
        columns: Int
    ) -> (blocksPerRow: Int, rowBytes: Int, totalBytes: Int)? {
        let blocksPerRow = columns / blockElements
        guard blocksPerRow > 0 else { return nil }
        let (rowBytes64, rowOverflow) = UInt64(blocksPerRow).multipliedReportingOverflow(by: UInt64(blockBytes))
        guard !rowOverflow, let rowBytes = Int(exactly: rowBytes64) else { return nil }
        let (totalBytes64, totalOverflow) = UInt64(outputs).multipliedReportingOverflow(by: rowBytes64)
        guard !totalOverflow, let totalBytes = Int(exactly: totalBytes64) else { return nil }
        return (blocksPerRow, rowBytes, totalBytes)
    }

    private static func makeMeta(_ spec: MuseGlimmerQ4KValidatedShape) -> MLXArray {
        MLXArray([
            UInt32(spec.rows),
            UInt32(spec.outputs),
            UInt32(spec.columns),
            UInt32(spec.blocksPerRow),
            0, 0, 0, 0,
        ])
    }

    private static func rowTile(for rows: Int) -> Int {
        if rows <= 8 { return 8 }
        if rows <= 16 { return 16 }
        return 32
    }

    private static func runGEMV(
        _ x: MLXArray,
        packed: MLXArray,
        meta: MLXArray,
        spec: MuseGlimmerQ4KValidatedShape
    ) -> MLXArray {
        let groups = (spec.outputs + 15) / 16
        return MuseGlimmerQ4KMatrixRowsMSL.gemvKernel(
            [x, packed, meta],
            template: [("T", x.dtype)],
            grid: (32, 4 * groups, 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[1, spec.outputs]],
            outputDTypes: [x.dtype]
        )[0]
    }

    private static func runMatrixQMM(
        _ x: MLXArray,
        packed: MLXArray,
        meta: MLXArray,
        spec: MuseGlimmerQ4KValidatedShape
    ) -> MLXArray {
        let mTile = rowTile(for: spec.rows)
        let nTiles = (spec.outputs + 31) / 32
        let useHalfMMA = x.dtype == .float16
        return MuseGlimmerQ4KMatrixRowsMSL.qmmKernel(
            [x, packed, meta],
            template: [
                ("T", x.dtype),
                ("MT", mTile),
                ("HALF_MMA", useHalfMMA),
            ],
            grid: (128 * nTiles, 1, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[spec.rows, spec.outputs]],
            outputDTypes: [x.dtype]
        )[0]
    }
}
