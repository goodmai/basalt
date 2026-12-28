import BasaltCore
import Foundation
import Metal
import MLX
import MLXNN
import Synchronization

public struct Apple9Q4SGMatrixTelemetry: Sendable, Equatable {
    public var bf16Hits: UInt64 = 0
    public var fp32Hits: UInt64 = 0
    public var fallbackHits: UInt64 = 0
    public var lastFallbackReason: String?

    public var totalHits: UInt64 {
        bf16Hits &+ fp32Hits
    }

    public init() {}
}

public struct Apple9Q4SGMatrixPlan: Sendable, Equatable {
    public let rows: Int
    public let outputs: Int
    public let columns: Int
    public let outputDType: DType
    public let useBFloat16MMA: Bool

    public var nTiles: Int {
        (outputs + 31) / 32
    }

    public init(rows: Int, outputs: Int, columns: Int, outputDType: DType, useBFloat16MMA: Bool) {
        self.rows = rows
        self.outputs = outputs
        self.columns = columns
        self.outputDType = outputDType
        self.useBFloat16MMA = useBFloat16MMA
    }
}

public enum Apple9Q4SGMatrixKernel {
    public static let kernelName = "apple9_q4_sgmatrix_decode"
    public static let kernelCategory = "quantized_decode"
    public static let rowRange = 1 ... 8
    public static let groupSize = 64
    public static let bits = 4
    public static let supportedDTypes: Set<DType> = [.bfloat16, .float32]

    private final class TelemetryBox: Sendable {
        let mutex = Synchronization::Mutex<Apple9Q4SGMatrixTelemetry>(Apple9Q4SGMatrixTelemetry())
        let registry: NativeKernelStatusRegistry

        init(registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry()) {
            self.registry = registry
        }
    }

    private static let globalTelemetry = TelemetryBox(registry: .shared)
    @TaskLocal private static var scopedTelemetry: TelemetryBox?
    @TaskLocal package static var forceApple9Override: Bool?

    private static let detectedApple9: Bool = {
        MTLCreateSystemDefaultDevice()?.supportsFamily(.apple9) ?? false
    }()

    private static let decodeKernel = MLXFast.metalKernel(
        name: kernelName,
        inputNames: ["x", "w", "scales", "biases", "meta"],
        outputNames: ["out"],
        source: Apple9Q4SGMatrixMSL.decodeSource,
        header: Apple9Q4SGMatrixMSL.header,
        ensureRowContiguous: true
    )

    public static func isApple9OrNewer() -> Bool {
        forceApple9Override ?? detectedApple9
    }

    public static func telemetrySnapshot() -> Apple9Q4SGMatrixTelemetry {
        (scopedTelemetry ?? globalTelemetry).mutex.withLock { $0 }
    }

    public static func withTelemetryScope<R>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () throws -> R
    ) rethrows -> (result: R, telemetry: Apple9Q4SGMatrixTelemetry) {
        let local = TelemetryBox(registry: registry)
        let result = try $scopedTelemetry.withValue(local) { try body() }
        return (result, local.mutex.withLock { $0 })
    }

    public static func withTelemetryScope<R>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () async throws -> R
    ) async rethrows -> (result: R, telemetry: Apple9Q4SGMatrixTelemetry) {
        let local = TelemetryBox(registry: registry)
        let result = try await $scopedTelemetry.withValue(local) { try await body() }
        return (result, local.mutex.withLock { $0 })
    }

    public static func dispatch(
        _ x2d: MLXArray,
        weights: MLXArray,
        scales: MLXArray,
        biases: MLXArray
    ) -> MLXArray? {
        let validated = validatePlan(x2d: x2d, weights: weights, scales: scales, biases: biases)
        guard let plan = validated.plan else {
            recordFallback(validated.reason ?? "invalid_inputs")
            return nil
        }
        recordHit(useBFloat16: plan.useBFloat16MMA)
        let meta = MLXArray([
            UInt32(plan.rows), UInt32(plan.outputs), UInt32(plan.columns),
            0, 0, 0, 0, 0,
        ])
        return decodeKernel(
            [contiguous(x2d), contiguous(weights), contiguous(scales), contiguous(biases), meta],
            template: [
                ("T", plan.outputDType),
                ("IS_BF16", plan.useBFloat16MMA),
            ],
            grid: (128, plan.nTiles, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[plan.rows, plan.outputs]],
            outputDTypes: [plan.outputDType]
        )[0]
    }

    public static func matmul(
        _ x: MLXArray,
        weights: MLXArray,
        scales: MLXArray,
        biases: MLXArray,
        useMetal: Bool = true
    ) -> MLXArray {
        guard useMetal else {
            recordFallback("metal_disabled")
            return stockAffineMatmul(x, weights: weights, scales: scales, biases: biases)
        }
        guard x.ndim >= 1, x.size > 0, weights.ndim == 2 else {
            recordFallback("empty_or_invalid_shape")
            return stockAffineMatmul(x, weights: weights, scales: scales, biases: biases)
        }
        let columns = x.dim(-1)
        let rows = columns > 0 ? x.size / columns : 0
        if let fast = dispatch(x.reshaped(rows, columns), weights: weights, scales: scales, biases: biases) {
            return fast.reshaped(Array(x.shape.dropLast()) + [weights.dim(0)])
        }
        return stockAffineMatmul(x, weights: weights, scales: scales, biases: biases)
    }

    public static func linear(
        _ x: MLXArray,
        weights: AffineQuantizedWeights,
        useMetal: Bool = true
    ) -> MLXArray {
        guard weights.mode == .affine,
              weights.globalScale == nil,
              weights.bits == bits,
              weights.groupSize == groupSize,
              let qBiases = weights.biases
        else {
            recordFallback("ineligible_quant_config")
            return FusedTransformerKernels.stockMatmul(x, weights: weights)
        }
        let out = matmul(x, weights: weights.weight, scales: weights.scales, biases: qBiases, useMetal: useMetal)
        return weights.bias.map { out + $0 } ?? out
    }

    public static func linear(_ x: MLXArray, layer: QuantizedLinear, useMetal: Bool = true) -> MLXArray {
        guard type(of: layer) == QuantizedLinear.self else { return layer(x) }
        return linear(x, weights: AffineQuantizedWeights(layer), useMetal: useMetal)
    }

    @discardableResult
    public static func install(in model: Module) -> Int {
        let updates = model.leafModules().flattened().compactMap { path, module -> (String, Module)? in
            guard let layer = module as? QuantizedLinear,
                  type(of: layer) == QuantizedLinear.self,
                  supportsLayer(layer)
            else { return nil }
            return (path, Apple9Q4SGMatrixLinear(replacing: layer))
        }
        if !updates.isEmpty {
            model.update(modules: ModuleChildren.unflattened(updates))
            model.invalidateCompiledTraces()
        }
        return updates.count
    }
}

extension Apple9Q4SGMatrixKernel {
    public static func supportsLayer(_ layer: QuantizedLinear) -> Bool {
        guard hasSupportedLayerMetadata(layer), let qBiases = layer.biases else { return false }
        let (outputs, columns) = layer.shape
        guard outputs > 0, columns >= groupSize, columns.isMultiple(of: groupSize) else { return false }
        let expectedGroups = columns / groupSize
        return layer.weight.dim(1) == columns / 8
            && layer.scales.shape == [outputs, expectedGroups]
            && qBiases.shape == [outputs, expectedGroups]
    }

    private static func hasSupportedLayerMetadata(_ layer: QuantizedLinear) -> Bool {
        guard layer.mode == .affine, layer.globalScale == nil else { return false }
        guard layer.bits == bits, layer.groupSize == groupSize else { return false }
        guard layer.weight.ndim == 2, layer.weight.dtype == .uint32 else { return false }
        guard supportedDTypes.contains(layer.scales.dtype) else { return false }
        return layer.biases?.dtype == layer.scales.dtype
    }

    private static func recordHit(useBFloat16: Bool) {
        let box = scopedTelemetry ?? globalTelemetry
        box.mutex.withLock { state in
            if useBFloat16 {
                state.bf16Hits &+= 1
            } else {
                state.fp32Hits &+= 1
            }
        }
        box.registry.recordKernelHit(kernelName, category: kernelCategory, uses64BitOffsets: true)
    }

    private static func recordFallback(_ reason: String) {
        let box = scopedTelemetry ?? globalTelemetry
        box.mutex.withLock { state in
            state.fallbackHits &+= 1
            state.lastFallbackReason = reason
        }
        box.registry.recordKernelFallback(kernelName, category: kernelCategory, reason: reason)
    }

    private static func validatePlan(
        x2d: MLXArray,
        weights: MLXArray,
        scales: MLXArray,
        biases: MLXArray
    ) -> (plan: Apple9Q4SGMatrixPlan?, reason: String?) {
        if let deviceReason = validateDeviceAndMetadata(x2d: x2d, weights: weights, scales: scales, biases: biases) {
            return (nil, deviceReason)
        }
        return validateGeometry(x2d: x2d, weights: weights, scales: scales, biases: biases)
    }

    private static func validateDeviceAndMetadata(
        x2d: MLXArray,
        weights: MLXArray,
        scales: MLXArray,
        biases: MLXArray
    ) -> String? {
        guard Device.defaultDevice() == .gpu else { return "cpu_device" }
        guard isApple9OrNewer() else { return "non_apple9_gpu" }
        guard x2d.ndim == 2, weights.ndim == 2, scales.ndim == 2, biases.ndim == 2 else {
            return "invalid_rank"
        }
        guard weights.dtype == .uint32,
              supportedDTypes.contains(x2d.dtype),
              supportedDTypes.contains(scales.dtype),
              biases.dtype == scales.dtype
        else { return "unsupported_dtype" }
        return nil
    }

    private static func validateGeometry(
        x2d: MLXArray,
        weights: MLXArray,
        scales: MLXArray,
        biases: MLXArray
    ) -> (plan: Apple9Q4SGMatrixPlan?, reason: String?) {
        let rows = x2d.dim(0)
        let columns = x2d.dim(1)
        let outputs = weights.dim(0)
        if let dimReason = validateDimensions(rows: rows, outputs: outputs, columns: columns) {
            return (nil, dimReason)
        }
        let expectedWords = columns / 8
        let expectedGroups = columns / groupSize
        guard weights.dim(1) == expectedWords,
              scales.shape == [outputs, expectedGroups],
              biases.shape == [outputs, expectedGroups]
        else { return (nil, "shape_mismatch") }
        let nTiles = (outputs + 31) / 32
        guard nTiles <= Int(Int32.max),
              !hasOffsetOverflow(rows: rows, outputs: outputs, columns: columns, words: expectedWords)
        else { return (nil, "offset_overflow") }
        let outDType: DType = (x2d.dtype == .bfloat16 && scales.dtype == .bfloat16) ? .bfloat16 : .float32
        return (
            Apple9Q4SGMatrixPlan(
                rows: rows,
                outputs: outputs,
                columns: columns,
                outputDType: outDType,
                useBFloat16MMA: x2d.dtype == .bfloat16
            ),
            nil
        )
    }

    private static func validateDimensions(rows: Int, outputs: Int, columns: Int) -> String? {
        guard rowRange.contains(rows) else { return "unsupported_rows" }
        guard columns >= groupSize, columns.isMultiple(of: groupSize), outputs > 0 else {
            return "invalid_shape"
        }
        guard rows <= Int(UInt32.max), columns <= Int(UInt32.max), outputs <= Int(UInt32.max) else {
            return "dim_overflow"
        }
        return nil
    }

    private static func hasOffsetOverflow(rows: Int, outputs: Int, columns: Int, words: Int) -> Bool {
        UInt64(outputs).multipliedReportingOverflow(by: UInt64(words)).overflow
            || UInt64(rows).multipliedReportingOverflow(by: UInt64(columns)).overflow
            || UInt64(rows).multipliedReportingOverflow(by: UInt64(outputs)).overflow
    }

    private static func stockAffineMatmul(
        _ x: MLXArray,
        weights: MLXArray,
        scales: MLXArray,
        biases: MLXArray
    ) -> MLXArray {
        if x.ndim > 0, x.size == 0, weights.ndim == 2 {
            let outDType: DType = x.dtype == scales.dtype ? x.dtype : .float32
            return MLXArray.zeros(Array(x.shape.dropLast()) + [weights.dim(0)], dtype: outDType)
        }
        return MLX.quantizedMM(
            x,
            weights,
            scales: scales,
            biases: biases,
            transpose: true,
            groupSize: groupSize,
            bits: bits,
            mode: .affine
        )
    }
}

public final class Apple9Q4SGMatrixLinear: QuantizedLinear {
    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard !training else { return super.callAsFunction(x) }
        return Apple9Q4SGMatrixKernel.linear(x, weights: AffineQuantizedWeights(self))
    }

    public init(replacing layer: QuantizedLinear) {
        super.init(
            weight: layer.weight,
            bias: layer.bias,
            scales: layer.scales,
            biases: layer.biases,
            groupSize: layer.groupSize,
            bits: layer.bits,
            mode: layer.mode,
            globalScale: layer.globalScale
        )
        freeze()
        train(false)
    }
}
