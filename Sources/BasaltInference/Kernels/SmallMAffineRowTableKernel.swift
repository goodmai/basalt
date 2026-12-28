import BasaltCore
import Foundation
import MLX
import MLXNN
import Synchronization

public enum SmallMAffineRowTableVariant: String, Sendable, Equatable {
    case fastQ4G64 = "fast_q4_g64"
    case generalAffine = "general_affine"
}

public struct SmallMAffineRowTablePlan: Sendable, Equatable {
    public let rows: Int
    public let outputs: Int
    public let columns: Int
    public let rowTiles: Int
    public let bits: Int
    public let groupSize: Int
    public let dtype: DType
    public let variant: SmallMAffineRowTableVariant

    var usesGroupedReduction: Bool {
        variant == .fastQ4G64 && dtype == .bfloat16
            && (9 ... 12).contains(rows)
            && (256 ... 2048).contains(columns)
            && (16 ... 8192).contains(outputs)
            && min(columns, outputs) < 512
    }

    public init(
        rows: Int,
        outputs: Int,
        columns: Int,
        bits: Int,
        groupSize: Int,
        dtype: DType
    ) {
        self.rows = rows
        self.outputs = outputs
        self.columns = columns
        self.rowTiles = (rows + 7) / 8
        self.bits = bits
        self.groupSize = groupSize
        self.dtype = dtype
        let isFast = bits == 4
            && groupSize == 64
            && columns.isMultiple(of: 128)
            && outputs.isMultiple(of: 16)
        self.variant = isFast ? .fastQ4G64 : .generalAffine
    }
}

public struct SmallMAffineRowTableTelemetry: Sendable, Equatable {
    public var fastQ4G64Hits: UInt64 = 0
    public var generalAffineHits: UInt64 = 0
    public var fallbackHits: UInt64 = 0
    public var lastFallbackReason: String?

    public var totalMetalHits: UInt64 {
        fastQ4G64Hits &+ generalAffineHits
    }

    public init() {}
}

public enum SmallMAffineRowTableKernel {
    public static let kernelStatusName = "smallm_affine_row_table"
    public static let kernelStatusCategory = "smallm_affine"
    public static let bf16RowRange = 9 ... 32
    public static let fp32RowRange = 9 ... 32
    public static let fp16RowRange = 9 ... 24
    public static let supportedBits: Set<Int> = [4, 6, 8]
    public static let supportedGroupSizes: Set<Int> = [32, 64, 128]
    public static let supportedDTypes: Set<DType> = [.bfloat16, .float16, .float32]

    private final class TelemetryBox: Sendable {
        let mutex = Mutex<SmallMAffineRowTableTelemetry>(SmallMAffineRowTableTelemetry())
        let registry: NativeKernelStatusRegistry

        init(registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry()) {
            self.registry = registry
        }
    }

    private static let globalTelemetry = TelemetryBox(registry: .shared)
    @TaskLocal private static var scopedTelemetry: TelemetryBox?

    private static let fastQ4G64Kernel = MLXFast.metalKernel(
        name: "smallm_affine_row_table_q4g64",
        inputNames: ["x", "w", "scales", "biases", "meta"],
        outputNames: ["out"],
        source: SmallMAffineRowTableMSL.fastQ4G64Source,
        header: SmallMAffineRowTableMSL.header,
        ensureRowContiguous: true
    )

    private static let groupedQ4G64Kernel = MLXFast.metalKernel(
        name: "smallm_affine_row_table_grouped_q4g64",
        inputNames: ["x", "w", "scales", "biases", "meta"],
        outputNames: ["out"],
        source: SmallMAffineRowTableMSL.groupedQ4G64Source,
        header: SmallMAffineRowTableMSL.header,
        ensureRowContiguous: true
    )

    private static let generalAffineKernel = MLXFast.metalKernel(
        name: "smallm_affine_row_table_general",
        inputNames: ["x", "w", "scales", "biases", "meta"],
        outputNames: ["out"],
        source: SmallMAffineRowTableMSL.generalAffineSource,
        header: SmallMAffineRowTableMSL.header,
        ensureRowContiguous: true
    )

    public static func rowRange(for dtype: DType) -> ClosedRange<Int>? {
        switch dtype {
        case .bfloat16: bf16RowRange
        case .float32: fp32RowRange
        case .float16: fp16RowRange
        default: nil
        }
    }

    public static func telemetrySnapshot() -> SmallMAffineRowTableTelemetry {
        (scopedTelemetry ?? globalTelemetry).mutex.withLock { $0 }
    }

    public static func resetTelemetry() {
        (scopedTelemetry ?? globalTelemetry).mutex.withLock { $0 = SmallMAffineRowTableTelemetry() }
    }

    public static func withTelemetryScope<R>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () throws -> R
    ) rethrows -> (result: R, telemetry: SmallMAffineRowTableTelemetry) {
        let local = TelemetryBox(registry: registry)
        let result = try $scopedTelemetry.withValue(local) { try body() }
        return (result, local.mutex.withLock { $0 })
    }

    public static func withTelemetryScope<R>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () async throws -> R
    ) async rethrows -> (result: R, telemetry: SmallMAffineRowTableTelemetry) {
        let local = TelemetryBox(registry: registry)
        let result = try await $scopedTelemetry.withValue(local) { try await body() }
        return (result, local.mutex.withLock { $0 })
    }

    public static func plan(
        rows: Int,
        columns: Int,
        weights: AffineQuantizedWeights,
        dtype: DType
    ) -> SmallMAffineRowTablePlan? {
        switch evaluateDispatch(rows: rows, columns: columns, weights: weights, dtype: dtype) {
        case .eligible(let plan): plan
        case .fallback: nil
        }
    }

    public static func supports(
        rows: Int,
        columns: Int,
        weights: AffineQuantizedWeights,
        dtype: DType
    ) -> Bool {
        plan(rows: rows, columns: columns, weights: weights, dtype: dtype) != nil
    }

    public static func dispatch(_ x2d: MLXArray, weights: AffineQuantizedWeights) -> MLXArray? {
        guard x2d.ndim == 2 else {
            recordFallback(reason: "non_2d_dispatch_input")
            return nil
        }
        switch evaluateDispatch(rows: x2d.dim(0), columns: x2d.dim(1), weights: weights, dtype: x2d.dtype) {
        case .eligible(let plan):
            return execute(x2d: x2d, weights: weights, plan: plan)
        case .fallback(let reason):
            recordFallback(reason: reason)
            return nil
        }
    }

    public static func matmul(
        _ x: MLXArray,
        weights: AffineQuantizedWeights,
        useMetal: Bool = true
    ) -> MLXArray {
        let columns = x.ndim > 0 ? x.dim(-1) : 0
        let rows = columns > 0 ? x.size / columns : 0
        guard useMetal else {
            recordFallback(reason: "metal_disabled")
            return FusedTransformerKernels.stockMatmul(x, weights: weights)
        }
        guard x.ndim >= 1, rows > 0, columns > 0 else {
            recordFallback(reason: "empty_input")
            return FusedTransformerKernels.stockMatmul(x, weights: weights)
        }
        switch evaluateDispatch(rows: rows, columns: columns, weights: weights, dtype: x.dtype) {
        case .eligible(let plan):
            let out = execute(x2d: x.reshaped(rows, columns), weights: weights, plan: plan)
            let shaped = out.reshaped(Array(x.shape.dropLast()) + [plan.outputs])
            return weights.bias.map { shaped + $0 } ?? shaped
        case .fallback(let reason):
            recordFallback(reason: reason)
            return FusedTransformerKernels.stockMatmul(x, weights: weights)
        }
    }

    public static func matmul(
        _ x: MLXArray,
        linear: QuantizedLinear,
        useMetal: Bool = true
    ) -> MLXArray {
        guard type(of: linear) == QuantizedLinear.self, !linear.training else {
            recordFallback(reason: linear.training ? "training_mode" : "custom_linear_subclass")
            return linear(x)
        }
        return matmul(x, weights: AffineQuantizedWeights(linear), useMetal: useMetal)
    }
}

extension SmallMAffineRowTableKernel {
    private enum DispatchDecision {
        case eligible(SmallMAffineRowTablePlan)
        case fallback(String)
    }

    private static func evaluateDispatch(
        rows: Int,
        columns: Int,
        weights: AffineQuantizedWeights,
        dtype: DType
    ) -> DispatchDecision {
        guard Device.defaultDevice() == .gpu else {
            return .fallback("cpu_device")
        }
        guard let allowedRows = rowRange(for: dtype) else {
            return .fallback("unsupported_dtype")
        }
        guard allowedRows.contains(rows) else {
            return .fallback("rows_out_of_window")
        }
        if let metaFailure = validateMetadata(weights: weights, dtype: dtype) {
            return .fallback(metaFailure)
        }
        return validateShapesAndBounds(rows: rows, columns: columns, weights: weights, dtype: dtype)
    }

    private static func validateMetadata(weights: AffineQuantizedWeights, dtype: DType) -> String? {
        guard weights.mode == .affine, weights.globalScale == nil else {
            return "unsupported_quant_mode"
        }
        guard weights.weight.dtype == .uint32 else {
            return "unsupported_weight_dtype"
        }
        guard supportedBits.contains(weights.bits) else {
            return "unsupported_bits"
        }
        guard supportedGroupSizes.contains(weights.groupSize) else {
            return "unsupported_group_size"
        }
        guard let biases = weights.biases, weights.scales.dtype == dtype, biases.dtype == dtype else {
            return "mismatched_scale_dtype"
        }
        guard weights.bias?.dtype != .float64 else {
            return "float64_bias"
        }
        return nil
    }

    private static func validateShapesAndBounds(
        rows: Int,
        columns: Int,
        weights: AffineQuantizedWeights,
        dtype: DType
    ) -> DispatchDecision {
        guard columns >= weights.groupSize, columns.isMultiple(of: weights.groupSize) else {
            return .fallback("unaligned_k")
        }
        guard weights.weight.ndim == 2, weights.scales.ndim == 2,
              let biases = weights.biases, biases.ndim == 2
        else {
            return .fallback("invalid_weight_rank")
        }
        let outputs = weights.scales.dim(0)
        guard outputs > 0 else {
            return .fallback("empty_outputs")
        }
        guard let expectedPacked = validatedPackedCols(rows: rows, outputs: outputs, columns: columns, weights: weights) else {
            return .fallback("offset_overflow")
        }
        let expectedGroups = columns / weights.groupSize
        guard weights.scales.dim(1) == expectedGroups,
              biases.shape == [outputs, expectedGroups],
              weights.weight.shape == [outputs, expectedPacked]
        else {
            return .fallback("shape_mismatch")
        }
        return .eligible(SmallMAffineRowTablePlan(
            rows: rows, outputs: outputs, columns: columns,
            bits: weights.bits, groupSize: weights.groupSize, dtype: dtype
        ))
    }

    private static func validatedPackedCols(
        rows: Int,
        outputs: Int,
        columns: Int,
        weights: AffineQuantizedWeights
    ) -> Int? {
        guard rows <= Int(UInt32.max), outputs <= Int(UInt32.max), columns <= Int(UInt32.max) else {
            return nil
        }
        let (bitsTotal, bitsOverflow) = UInt64(columns).multipliedReportingOverflow(by: UInt64(weights.bits))
        guard !bitsOverflow, bitsTotal.isMultiple(of: 32) else {
            return nil
        }
        let packedU64 = bitsTotal / 32
        guard packedU64 <= UInt64(Int.max) else {
            return nil
        }
        let expectedGroups = UInt64(columns / weights.groupSize)
        let (_, xOverflow) = UInt64(rows).multipliedReportingOverflow(by: UInt64(columns))
        let (_, yOverflow) = UInt64(rows).multipliedReportingOverflow(by: UInt64(outputs))
        let (_, wOverflow) = UInt64(outputs).multipliedReportingOverflow(by: packedU64)
        let (_, sbOverflow) = UInt64(outputs).multipliedReportingOverflow(by: expectedGroups)
        let nTiles = (outputs + 15) / 16
        guard !xOverflow, !yOverflow, !wOverflow, !sbOverflow, nTiles <= Int(Int32.max) / 64 else {
            return nil
        }
        return Int(packedU64)
    }
}

extension SmallMAffineRowTableKernel {
    private static func execute(
        x2d: MLXArray,
        weights: AffineQuantizedWeights,
        plan: SmallMAffineRowTablePlan
    ) -> MLXArray {
        guard let biases = weights.biases else {
            recordFallback(reason: "missing_biases")
            return FusedTransformerKernels.stockMatmul(x2d, weights: weights)
        }
        recordHit(variant: plan.variant)
        let xClean = contiguous(x2d)
        let meta = MLXArray([
            UInt32(plan.rows), UInt32(plan.outputs), UInt32(plan.columns),
            0, 0, 0, 0, 0,
        ])
        let nTiles = (plan.outputs + 15) / 16
        let inputs = [xClean, weights.weight, weights.scales, biases, meta]
        switch plan.variant {
        case .fastQ4G64:
            if plan.usesGroupedReduction {
                return groupedQ4G64Kernel(
                    inputs,
                    template: [("T", plan.dtype), ("V", (plan.rows + 1) / 2)],
                    grid: (64 * (plan.outputs / 8), 2, 1),
                    threadGroup: (64, 1, 1),
                    outputShapes: [[plan.rows, plan.outputs]],
                    outputDTypes: [plan.dtype]
                )[0]
            }
            return fastQ4G64Kernel(
                inputs,
                template: [("T", plan.dtype), ("TB", plan.rowTiles)],
                grid: (64 * nTiles, 1, 1),
                threadGroup: (64, 1, 1),
                outputShapes: [[plan.rows, plan.outputs]],
                outputDTypes: [plan.dtype]
            )[0]
        case .generalAffine:
            return generalAffineKernel(
                inputs,
                template: [
                    ("T", plan.dtype),
                    ("TB", plan.rowTiles),
                    ("B", plan.bits),
                    ("G", plan.groupSize),
                ],
                grid: (64 * nTiles, 1, 1),
                threadGroup: (64, 1, 1),
                outputShapes: [[plan.rows, plan.outputs]],
                outputDTypes: [plan.dtype]
            )[0]
        }
    }

    private static func recordHit(variant: SmallMAffineRowTableVariant) {
        let box = scopedTelemetry ?? globalTelemetry
        box.mutex.withLock { state in
            switch variant {
            case .fastQ4G64: state.fastQ4G64Hits &+= 1
            case .generalAffine: state.generalAffineHits &+= 1
            }
        }
        box.registry.recordKernelHit(kernelStatusName, category: kernelStatusCategory, uses64BitOffsets: true)
    }

    private static func recordFallback(reason: String) {
        let box = scopedTelemetry ?? globalTelemetry
        box.mutex.withLock { state in
            state.fallbackHits &+= 1
            state.lastFallbackReason = reason
        }
        box.registry.recordKernelFallback(kernelStatusName, category: kernelStatusCategory, reason: reason)
    }
}
