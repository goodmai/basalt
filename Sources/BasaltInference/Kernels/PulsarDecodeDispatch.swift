import BasaltCore
import Foundation
import Metal
import MLX
import MLXNN
import Synchronization

public struct PulsarHardwareProfile: Sendable, Codable, Equatable {
    public let gpuFamily: AppleGPUFamilyTier
    public let gpuCores: Int

    public init(gpuFamily: AppleGPUFamilyTier, gpuCores: Int) {
        self.gpuFamily = gpuFamily
        self.gpuCores = gpuCores
    }

    public static func current() -> PulsarHardwareProfile {
        PulsarDecodeDispatch.currentHardware()
    }
}

public enum PulsarDecodeFallbackReason: String, Sendable, Codable, Equatable, CaseIterable {
    case metalDisabled = "metal_disabled"
    case cpuDevice = "cpu_device"
    case invalidShape = "invalid_shape"
    case unsupportedQuantMode = "unsupported_quant_mode"
    case unsupportedWeightDType = "unsupported_weight_dtype"
    case unsupportedBits = "unsupported_bits"
    case unsupportedGroupSize = "unsupported_group_size"
    case unsupportedDType = "unsupported_dtype"
    case unalignedInputColumns = "unaligned_input_columns"
    case shapeMismatch = "shape_mismatch"
    case offsetOverflow = "offset_overflow"
    case preApple9Family = "pre_apple9_family"
    case apple10UsesNAX = "apple10_uses_nax"
    case unknownGPUFamily = "unknown_gpu_family"
    case invalidGPUCores = "invalid_gpu_cores"
    case widePlainFallback = "wide_plain_fallback"
    case rowsOutOfSmallMWindow = "rows_out_of_smallm_window"
    case rowsAboveDispatchWindow = "rows_above_dispatch_window"
    case trainingMode = "training_mode"
    case customLinearSubclass = "custom_linear_subclass"
    case kernelRejected = "kernel_rejected"
}

public enum PulsarDecodeRoute: Sendable, Equatable {
    case apple9SGMatrix(Apple9SGMatrixPlan)
    case smallMRowTable(SmallMAffineRowTablePlan)
    case stockFallback(PulsarDecodeFallbackReason)

    public var isNativeMetal: Bool {
        switch self {
        case .apple9SGMatrix, .smallMRowTable: true
        case .stockFallback: false
        }
    }

    public var fallbackReason: PulsarDecodeFallbackReason? {
        if case .stockFallback(let reason) = self { return reason }
        return nil
    }

    public var apple9Plan: Apple9SGMatrixPlan? {
        if case .apple9SGMatrix(let plan) = self { return plan }
        return nil
    }

    public var smallMPlan: SmallMAffineRowTablePlan? {
        if case .smallMRowTable(let plan) = self { return plan }
        return nil
    }
}

public struct PulsarQuantizationSpec: Sendable, Equatable {
    public let bits: Int
    public let groupSize: Int
    public let mode: QuantizationMode
    public let hasBiases: Bool
    public let hasGlobalScale: Bool

    public init(
        bits: Int, groupSize: Int, mode: QuantizationMode = .affine,
        hasBiases: Bool = true, hasGlobalScale: Bool = false
    ) {
        (self.bits, self.groupSize, self.mode, self.hasBiases, self.hasGlobalScale) =
            (bits, groupSize, mode, hasBiases, hasGlobalScale)
    }
}

public struct PulsarDTypeSpec: Sendable, Equatable {
    public let input: DType
    public let scales: DType
    public let biases: DType?
    public let weight: DType
    public let additiveBias: DType?

    public init(
        input: DType, scales: DType, biases: DType?,
        weight: DType = .uint32, additiveBias: DType? = nil
    ) {
        (self.input, self.scales, self.biases, self.weight, self.additiveBias) =
            (input, scales, biases, weight, additiveBias)
    }
}

public struct PulsarDecodeDispatchRequest: Sendable, Equatable {
    public let rows: Int
    public let columns: Int
    public let outputs: Int
    public let quantization: PulsarQuantizationSpec
    public let dtypes: PulsarDTypeSpec
    public let hardware: PulsarHardwareProfile
    public var isGPU = true
    public var useMetal = true
    public var epilogue: Apple9SGMatrixEpilogue = .affine

    public init(
        rows: Int, columns: Int, outputs: Int,
        quantization: PulsarQuantizationSpec, dtypes: PulsarDTypeSpec, hardware: PulsarHardwareProfile
    ) {
        (self.rows, self.columns, self.outputs) = (rows, columns, outputs)
        (self.quantization, self.dtypes, self.hardware) = (quantization, dtypes, hardware)
    }

    public func with(
        isGPU: Bool? = nil, useMetal: Bool? = nil, epilogue: Apple9SGMatrixEpilogue? = nil
    ) -> PulsarDecodeDispatchRequest {
        var copy = self
        if let isGPU { copy.isGPU = isGPU }
        if let useMetal { copy.useMetal = useMetal }
        if let epilogue { copy.epilogue = epilogue }
        return copy
    }
}

public struct PulsarDecodeTelemetrySnapshot: Sendable, Codable, Equatable {
    public let apple9SGMatrixHits: Int
    public let smallMRowTableHits: Int
    public let stockFallbackHits: Int

    public var totalNativeHits: Int {
        Int(clamping: Int128(max(0, apple9SGMatrixHits)) + Int128(max(0, smallMRowTableHits)))
    }

    public var totalDispatches: Int {
        Int(clamping: Int128(max(0, apple9SGMatrixHits)) + Int128(max(0, smallMRowTableHits)) + Int128(max(0, stockFallbackHits)))
    }

    public var nativeHitRate: Double {
        let nativeSum = Int128(max(0, apple9SGMatrixHits)) + Int128(max(0, smallMRowTableHits))
        let totalSum = nativeSum + Int128(max(0, stockFallbackHits))
        guard totalSum > 0 else { return 0.0 }
        let rate = Double(nativeSum) / Double(totalSum)
        return rate.isFinite ? min(1.0, max(0.0, rate)) : 0.0
    }

    public init(apple9SGMatrixHits: Int = 0, smallMRowTableHits: Int = 0, stockFallbackHits: Int = 0) {
        self.apple9SGMatrixHits = max(0, apple9SGMatrixHits)
        self.smallMRowTableHits = max(0, smallMRowTableHits)
        self.stockFallbackHits = max(0, stockFallbackHits)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let a9 = try c.decode(Int.self, forKey: .apple9SGMatrixHits)
        let sm = try c.decode(Int.self, forKey: .smallMRowTableHits)
        let fb = try c.decode(Int.self, forKey: .stockFallbackHits)
        guard a9 >= 0, sm >= 0, fb >= 0 else {
            throw DecodingError.dataCorrupted(.init(codingPath: c.codingPath, debugDescription: "PulsarDecodeTelemetrySnapshot counters must be non-negative"))
        }
        (apple9SGMatrixHits, smallMRowTableHits, stockFallbackHits) = (a9, sm, fb)
    }

    enum CodingKeys: String, CodingKey {
        case apple9SGMatrixHits = "apple9_sgmatrix_hits"
        case smallMRowTableHits = "smallm_row_table_hits"
        case stockFallbackHits = "stock_fallback_hits"
    }
}

public enum PulsarDecodeDispatch {
    public static let kernelStatusName = "pulsar_decode_dispatch"
    public static let apple9KernelStatusName = "pulsar_apple9_q4_sgmatrix"
    public static let smallMKernelStatusName = "pulsar_smallm_affine_row_table"
    public static let kernelCategory = "pulsar_decode"
    public static let maxDispatchRows = 32

    private final class AtomicTelemetryBox: Sendable {
        let apple9SGMatrixHits = Synchronization::Atomic<Int>(0)
        let smallMRowTableHits = Synchronization::Atomic<Int>(0)
        let stockFallbackHits = Synchronization::Atomic<Int>(0)
        let registry: NativeKernelStatusRegistry

        init(registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry()) {
            self.registry = registry
        }

        func recordApple9Hit() {
            _ = apple9SGMatrixHits.wrappingAdd(1, ordering: .relaxed)
            registry.recordKernelHit(PulsarDecodeDispatch.apple9KernelStatusName, category: PulsarDecodeDispatch.kernelCategory, uses64BitOffsets: true)
        }

        func recordSmallMHit() {
            _ = smallMRowTableHits.wrappingAdd(1, ordering: .relaxed)
            registry.recordKernelHit(PulsarDecodeDispatch.smallMKernelStatusName, category: PulsarDecodeDispatch.kernelCategory, uses64BitOffsets: true)
        }

        func recordStockFallback(reason: PulsarDecodeFallbackReason) {
            _ = stockFallbackHits.wrappingAdd(1, ordering: .relaxed)
            registry.recordKernelFallback(PulsarDecodeDispatch.kernelStatusName, category: PulsarDecodeDispatch.kernelCategory, reason: reason.rawValue)
        }

        func snapshot() -> PulsarDecodeTelemetrySnapshot {
            PulsarDecodeTelemetrySnapshot(
                apple9SGMatrixHits: apple9SGMatrixHits.load(ordering: .relaxed),
                smallMRowTableHits: smallMRowTableHits.load(ordering: .relaxed),
                stockFallbackHits: stockFallbackHits.load(ordering: .relaxed)
            )
        }

        func reset() {
            apple9SGMatrixHits.store(0, ordering: .relaxed)
            smallMRowTableHits.store(0, ordering: .relaxed)
            stockFallbackHits.store(0, ordering: .relaxed)
        }
    }

    private static let globalTelemetry = AtomicTelemetryBox(registry: .shared)
    @TaskLocal private static var scopedTelemetry: AtomicTelemetryBox?
    @TaskLocal package static var hardwareOverride: PulsarHardwareProfile?

    private static let detectedHardware: PulsarHardwareProfile = {
        guard let device = MTLCreateSystemDefaultDevice() else {
            return PulsarHardwareProfile(gpuFamily: .unknown, gpuCores: 0)
        }
        let family = AppleGPUFamilyTier.resolve(
            supportsApple9: device.supportsFamily(.apple9),
            supportsApple10: device.supportsFamily(.apple10)
        )
        let cores = HardwareFingerprint.current().gpuCoreCount
        return PulsarHardwareProfile(gpuFamily: family, gpuCores: cores > 0 ? cores : 10)
    }()

    public static func currentHardware() -> PulsarHardwareProfile {
        hardwareOverride ?? detectedHardware
    }

    public static func telemetrySnapshot() -> PulsarDecodeTelemetrySnapshot {
        (scopedTelemetry ?? globalTelemetry).snapshot()
    }

    public static func nativeKernelStatusSnapshot() -> NativeKernelStatusSnapshot {
        (scopedTelemetry ?? globalTelemetry).registry.snapshot()
    }

    public static func resetTelemetry() {
        (scopedTelemetry ?? globalTelemetry).reset()
    }

    public static func withTelemetryScope<R>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () throws -> R
    ) rethrows -> (result: R, telemetry: PulsarDecodeTelemetrySnapshot) {
        let local = AtomicTelemetryBox(registry: registry)
        let result = try $scopedTelemetry.withValue(local) { try body() }
        return (result, local.snapshot())
    }

    public static func withTelemetryScope<R>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () async throws -> R
    ) async rethrows -> (result: R, telemetry: PulsarDecodeTelemetrySnapshot) {
        let local = AtomicTelemetryBox(registry: registry)
        let result = try await $scopedTelemetry.withValue(local) { try await body() }
        return (result, local.snapshot())
    }

    fileprivate static func recordApple9Hit() {
        (scopedTelemetry ?? globalTelemetry).recordApple9Hit()
    }

    fileprivate static func recordSmallMHit() {
        (scopedTelemetry ?? globalTelemetry).recordSmallMHit()
    }

    fileprivate static func recordStockFallback(reason: PulsarDecodeFallbackReason) {
        (scopedTelemetry ?? globalTelemetry).recordStockFallback(reason: reason)
    }
}

extension PulsarDecodeDispatch {
    public static func decide(_ request: PulsarDecodeDispatchRequest) -> PulsarDecodeRoute {
        if let envFailure = validateEnvironment(request) { return .stockFallback(envFailure) }
        if let quantFailure = validateQuantization(request) { return .stockFallback(quantFailure) }
        if Apple9Q4SGMatrixKernel.rowRange.contains(request.rows) { return decideApple9(request) }
        return decideSmallM(request)
    }

    private static func validateEnvironment(_ request: PulsarDecodeDispatchRequest) -> PulsarDecodeFallbackReason? {
        guard request.useMetal else { return .metalDisabled }
        guard request.isGPU else { return .cpuDevice }
        guard request.rows > 0, request.columns > 0, request.outputs > 0 else { return .invalidShape }
        guard request.rows <= maxDispatchRows else { return .rowsAboveDispatchWindow }
        return nil
    }

    private static func validateQuantization(_ request: PulsarDecodeDispatchRequest) -> PulsarDecodeFallbackReason? {
        let q = request.quantization
        guard q.mode == .affine, !q.hasGlobalScale, q.hasBiases else { return .unsupportedQuantMode }
        guard request.dtypes.weight == .uint32 else { return .unsupportedWeightDType }
        guard request.dtypes.additiveBias != .float64 else { return .unsupportedDType }
        guard q.bits > 0, q.groupSize > 0 else { return .unsupportedGroupSize }
        guard request.columns >= q.groupSize, request.columns.isMultiple(of: q.groupSize) else {
            return .unalignedInputColumns
        }
        guard validatedPackedColumns(request) != nil else { return .offsetOverflow }
        return nil
    }

    private static func validatedPackedColumns(_ request: PulsarDecodeDispatchRequest) -> Int? {
        guard request.rows <= Int(UInt32.max),
              request.columns <= Int(UInt32.max),
              request.outputs <= Int(UInt32.max)
        else { return nil }
        let (bitsTotal, bitsOverflow) = UInt64(request.columns)
            .multipliedReportingOverflow(by: UInt64(request.quantization.bits))
        guard !bitsOverflow, bitsTotal.isMultiple(of: 32) else { return nil }
        let packedU64 = bitsTotal / 32
        guard packedU64 <= UInt64(Int.max) else { return nil }
        let groupsU64 = UInt64(request.columns / request.quantization.groupSize)
        let o1 = UInt64(request.rows).multipliedReportingOverflow(by: UInt64(request.columns)).overflow
        let o2 = UInt64(request.rows).multipliedReportingOverflow(by: UInt64(request.outputs)).overflow
        let o3 = UInt64(request.outputs).multipliedReportingOverflow(by: packedU64).overflow
        let o4 = UInt64(request.outputs).multipliedReportingOverflow(by: groupsU64).overflow
        guard !o1, !o2, !o3, !o4 else { return nil }
        return Int(packedU64)
    }

    private static func decideApple9(_ request: PulsarDecodeDispatchRequest) -> PulsarDecodeRoute {
        let sgReq = Apple9SGMatrixRequest(
            rows: request.rows, inputSize: request.columns, outputSize: request.outputs,
            groupSize: request.quantization.groupSize, gpuCores: request.hardware.gpuCores,
            gpuFamily: request.hardware.gpuFamily
        ).with(epilogue: request.epilogue, isBFloat16: request.dtypes.input == .bfloat16)
        switch Apple9SGMatrixPlanCore.plan(sgReq) {
        case .unsupported(let reason): return .stockFallback(mapApple9Reason(reason))
        case .supported(let sgPlan): return validateApple9Kernel(request, plan: sgPlan)
        }
    }

    private static func validateApple9Kernel(
        _ request: PulsarDecodeDispatchRequest, plan: Apple9SGMatrixPlan
    ) -> PulsarDecodeRoute {
        guard request.quantization.bits == Apple9Q4SGMatrixKernel.bits else {
            return .stockFallback(.unsupportedBits)
        }
        guard request.quantization.groupSize == Apple9Q4SGMatrixKernel.groupSize else {
            return .stockFallback(.unsupportedGroupSize)
        }
        guard Apple9Q4SGMatrixKernel.supportedDTypes.contains(request.dtypes.input),
              Apple9Q4SGMatrixKernel.supportedDTypes.contains(request.dtypes.scales),
              request.dtypes.biases == request.dtypes.scales
        else { return .stockFallback(.unsupportedDType) }
        guard (request.outputs + 31) / 32 <= Int(Int32.max) else { return .stockFallback(.offsetOverflow) }
        return plan.usesWidePlainFallback ? .stockFallback(.widePlainFallback) : .apple9SGMatrix(plan)
    }

    private static func decideSmallM(_ request: PulsarDecodeDispatchRequest) -> PulsarDecodeRoute {
        guard SmallMAffineRowTableKernel.supportedDTypes.contains(request.dtypes.input) else {
            return .stockFallback(.unsupportedDType)
        }
        guard let allowedRows = SmallMAffineRowTableKernel.rowRange(for: request.dtypes.input),
              allowedRows.contains(request.rows)
        else { return .stockFallback(.rowsOutOfSmallMWindow) }
        guard SmallMAffineRowTableKernel.supportedBits.contains(request.quantization.bits) else {
            return .stockFallback(.unsupportedBits)
        }
        guard SmallMAffineRowTableKernel.supportedGroupSizes.contains(request.quantization.groupSize) else {
            return .stockFallback(.unsupportedGroupSize)
        }
        guard request.dtypes.scales == request.dtypes.input, request.dtypes.biases == request.dtypes.input else {
            return .stockFallback(.unsupportedDType)
        }
        guard (request.outputs + 15) / 16 <= Int(Int32.max) / 64 else { return .stockFallback(.offsetOverflow) }
        return .smallMRowTable(
            SmallMAffineRowTablePlan(
                rows: request.rows, outputs: request.outputs, columns: request.columns,
                bits: request.quantization.bits, groupSize: request.quantization.groupSize, dtype: request.dtypes.input
            )
        )
    }

    private static func mapApple9Reason(_ reason: Apple9SGMatrixUnsupportedReason) -> PulsarDecodeFallbackReason {
        switch reason {
        case .preApple9Family: .preApple9Family
        case .apple10OrNewerUsesNAX: .apple10UsesNAX
        case .unknownGPUFamily: .unknownGPUFamily
        case .rowsOutOfRange: .rowsAboveDispatchWindow
        case .unsupportedGroupSize: .unsupportedGroupSize
        case .inputSizeNotPositiveOrUnaligned: .unalignedInputColumns
        case .outputSizeNotPositive: .invalidShape
        case .gpuCoresNotPositive: .invalidGPUCores
        case .geometryOverflow: .offsetOverflow
        }
    }
}

extension PulsarDecodeDispatch {
    public static func plan(
        _ x: MLXArray, weights: AffineQuantizedWeights,
        useMetal: Bool = true, hardware: PulsarHardwareProfile? = nil
    ) -> PulsarDecodeRoute {
        if let rankFailure = validateRuntimeRanks(x, weights: weights, useMetal: useMetal) {
            return .stockFallback(rankFailure)
        }
        let columns = x.dim(-1)
        let rows = x.size / columns
        let outputs = weights.scales.dim(0)
        let request = makeRequest(
            rows: rows, columns: columns, outputs: outputs,
            inputDType: x.dtype, weights: weights, hardware: hardware ?? currentHardware()
        )
        let route = decide(request)
        guard route.isNativeMetal else { return route }
        return matchesPackedShapes(weights, columns: columns, outputs: outputs) ? route : .stockFallback(.shapeMismatch)
    }

    public static func matmul(_ x: MLXArray, weights: AffineQuantizedWeights, useMetal: Bool = true) -> MLXArray {
        switch plan(x, weights: weights, useMetal: useMetal) {
        case .apple9SGMatrix:
            return executeApple9(x, weights: weights)
        case .smallMRowTable:
            return executeSmallM(x, weights: weights)
        case .stockFallback(let reason):
            recordStockFallback(reason: reason)
            return FusedTransformerKernels.stockMatmul(x, weights: weights)
        }
    }

    public static func linear(_ x: MLXArray, layer: QuantizedLinear, useMetal: Bool = true) -> MLXArray {
        guard type(of: layer) == QuantizedLinear.self else {
            recordStockFallback(reason: .customLinearSubclass)
            return layer(x)
        }
        guard !layer.training else {
            recordStockFallback(reason: .trainingMode)
            return layer(x)
        }
        return matmul(x, weights: AffineQuantizedWeights(layer), useMetal: useMetal)
    }

    private static func validateRuntimeRanks(
        _ x: MLXArray, weights: AffineQuantizedWeights, useMetal: Bool
    ) -> PulsarDecodeFallbackReason? {
        guard useMetal else { return .metalDisabled }
        guard Device.defaultDevice() == .gpu else { return .cpuDevice }
        guard x.ndim >= 1, x.size > 0, x.dim(-1) > 0 else { return .invalidShape }
        guard weights.weight.ndim == 2, weights.scales.ndim == 2 else { return .invalidShape }
        if let biases = weights.biases, biases.ndim != 2 { return .invalidShape }
        return nil
    }

    private static func makeRequest(
        rows: Int, columns: Int, outputs: Int,
        inputDType: DType, weights: AffineQuantizedWeights, hardware: PulsarHardwareProfile
    ) -> PulsarDecodeDispatchRequest {
        PulsarDecodeDispatchRequest(
            rows: rows, columns: columns, outputs: outputs,
            quantization: PulsarQuantizationSpec(
                bits: weights.bits, groupSize: weights.groupSize, mode: weights.mode,
                hasBiases: weights.biases != nil, hasGlobalScale: weights.globalScale != nil
            ),
            dtypes: PulsarDTypeSpec(
                input: inputDType, scales: weights.scales.dtype, biases: weights.biases?.dtype,
                weight: weights.weight.dtype, additiveBias: weights.bias?.dtype
            ),
            hardware: hardware
        )
    }

    private static func matchesPackedShapes(_ weights: AffineQuantizedWeights, columns: Int, outputs: Int) -> Bool {
        let expectedPacked = (columns * weights.bits) / 32
        let expectedGroups = columns / weights.groupSize
        return weights.weight.shape == [outputs, expectedPacked]
            && weights.scales.shape == [outputs, expectedGroups]
            && weights.biases?.shape == [outputs, expectedGroups]
    }

    fileprivate static func executeApple9(_ x: MLXArray, weights: AffineQuantizedWeights) -> MLXArray {
        let columns = x.dim(-1)
        let rows = x.size / columns
        let outputs = weights.scales.dim(0)
        guard let biases = weights.biases,
              let fast = Apple9Q4SGMatrixKernel.dispatch(
                  x.reshaped(rows, columns), weights: weights.weight, scales: weights.scales, biases: biases
              )
        else {
            recordStockFallback(reason: .kernelRejected)
            return FusedTransformerKernels.stockMatmul(x, weights: weights)
        }
        recordApple9Hit()
        let shaped = fast.reshaped(Array(x.shape.dropLast()) + [outputs])
        return weights.bias.map { shaped + $0 } ?? shaped
    }

    fileprivate static func executeSmallM(_ x: MLXArray, weights: AffineQuantizedWeights) -> MLXArray {
        let columns = x.dim(-1)
        let rows = x.size / columns
        let outputs = weights.scales.dim(0)
        guard let fast = SmallMAffineRowTableKernel.dispatch(x.reshaped(rows, columns), weights: weights) else {
            recordStockFallback(reason: .kernelRejected)
            return FusedTransformerKernels.stockMatmul(x, weights: weights)
        }
        recordSmallMHit()
        let shaped = fast.reshaped(Array(x.shape.dropLast()) + [outputs])
        return weights.bias.map { shaped + $0 } ?? shaped
    }
}

extension PulsarDecodeDispatch {
    public static func supportsLayer(_ layer: QuantizedLinear) -> Bool {
        guard hasSupportedLayerMetadata(layer), let biases = layer.biases else { return false }
        let (outputs, columns) = layer.shape
        guard outputs > 0, columns >= layer.groupSize, columns.isMultiple(of: layer.groupSize),
              (columns * layer.bits).isMultiple(of: 32)
        else { return false }
        let expectedGroups = columns / layer.groupSize
        let expectedPacked = (columns * layer.bits) / 32
        return layer.weight.shape == [outputs, expectedPacked]
            && layer.scales.shape == [outputs, expectedGroups]
            && biases.shape == [outputs, expectedGroups]
    }

    package static func projectIfEligible(_ x: MLXArray, layer: Linear) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              let qLinear = layer as? QuantizedLinear, !qLinear.training,
              x.ndim > 0, x.dim(-1) > 0, x.size > 0,
              (1 ... maxDispatchRows).contains(x.size / x.dim(-1)),
              supportsLayer(qLinear)
        else { return nil }
        let weights = AffineQuantizedWeights(qLinear)
        switch plan(x, weights: weights) {
        case .apple9SGMatrix: return executeApple9(x, weights: weights)
        case .smallMRowTable: return executeSmallM(x, weights: weights)
        case .stockFallback: return nil
        }
    }

    @discardableResult
    public static func install(in model: Module) -> Int {
        let updates = model.leafModules().flattened().compactMap { path, module -> (String, Module)? in
            guard let layer = module as? QuantizedLinear, supportsLayer(layer) else { return nil }
            return (path, PulsarDecodeLinear(replacing: layer))
        }
        if !updates.isEmpty {
            model.update(modules: ModuleChildren.unflattened(updates))
            model.invalidateCompiledTraces()
        }
        return updates.count
    }

    private static func hasSupportedLayerMetadata(_ layer: QuantizedLinear) -> Bool {
        guard type(of: layer) == QuantizedLinear.self,
              layer.mode == .affine, layer.globalScale == nil,
              layer.weight.dtype == .uint32, layer.weight.ndim == 2, layer.scales.ndim == 2,
              let biases = layer.biases, biases.ndim == 2
        else { return false }
        return SmallMAffineRowTableKernel.supportedBits.contains(layer.bits)
            && SmallMAffineRowTableKernel.supportedGroupSizes.contains(layer.groupSize)
            && SmallMAffineRowTableKernel.supportedDTypes.contains(layer.scales.dtype)
            && biases.dtype == layer.scales.dtype
            && layer.bias?.dtype != .float64
    }
}

public final class PulsarDecodeLinear: QuantizedLinear {
    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard !training else { return super.callAsFunction(x) }
        return PulsarDecodeDispatch.matmul(x, weights: AffineQuantizedWeights(self))
    }

    public init(replacing layer: QuantizedLinear) {
        super.init(
            weight: layer.weight, bias: layer.bias, scales: layer.scales, biases: layer.biases,
            groupSize: layer.groupSize, bits: layer.bits, mode: layer.mode, globalScale: layer.globalScale
        )
        freeze()
        train(false)
    }
}
