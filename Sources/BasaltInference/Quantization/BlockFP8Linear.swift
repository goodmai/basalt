import BasaltCore
import Foundation
import MLX
import MLXNN
import Synchronization

package enum BlockFP8ScaleMode: Int, Sendable, Equatable {
    case perTensor = 0
    case perChannel = 1
    case block2D = 2
}

package struct BlockFP8NativeKernelStatus: Sendable, Equatable {
    package let gpuAvailable: Bool
    package let kernelsRegistered: [String]
    package let gemvDispatches: UInt64
    package let dequantDispatches: UInt64
    package let fallbackDispatches: UInt64
    package let lastFallbackReason: String?
}

package struct BlockFP8Layout: Sendable, Equatable {
    package let rows: Int
    package let cols: Int
    package let blockM: Int
    package let blockN: Int
    package let scaleMode: BlockFP8ScaleMode
    package let scaleRows: Int
    package let scaleCols: Int
    package let format: FP8Format

    package var isVec16Eligible: Bool {
        cols.isMultiple(of: 16) && (scaleMode != .block2D || blockN.isMultiple(of: 16))
    }

    package func withFormat(_ format: FP8Format) -> BlockFP8Layout {
        BlockFP8Layout(
            rows: rows, cols: cols, blockM: blockM, blockN: blockN,
            scaleMode: scaleMode, scaleRows: scaleRows, scaleCols: scaleCols, format: format
        )
    }

    package static func resolve(
        weightShape: [Int],
        scaleShape: [Int],
        blockM: Int,
        blockN: Int,
        path: String = "weight_scale_inv",
        format: FP8Format = .e4m3fn
    ) throws(BasaltError) -> BlockFP8Layout {
        guard weightShape.count == 2,
              let rows = weightShape.first,
              let cols = weightShape.last,
              rows > 0,
              cols > 0,
              rows <= Int(UInt32.max),
              cols <= Int(UInt32.max) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "BlockFP8Linear requires 2D non-empty weight within UInt32 bounds, got shape \(weightShape)"
            )
        }
        let resolved: BlockFP8Layout
        if blockM > 0 || blockN > 0 {
            resolved = try resolveExplicitBlock(
                rows: rows, cols: cols, scaleShape: scaleShape, blockM: blockM, blockN: blockN, path: path
            )
        } else {
            resolved = try resolveUnblocked(rows: rows, cols: cols, scaleShape: scaleShape, path: path)
        }
        return format == .e4m3fn ? resolved : resolved.withFormat(format)
    }

    package func makeMetaArray() -> MLXArray {
        let bm = scaleMode == .block2D ? blockM : 1
        let bn = scaleMode == .block2D ? blockN : 1
        let sc = scaleMode == .block2D ? scaleCols : 1
        let bmShift: UInt32 = (bm > 0 && (bm & (bm - 1)) == 0) ? UInt32(bm.trailingZeroBitCount) : 32
        let bnShift: UInt32 = (bn > 0 && (bn & (bn - 1)) == 0) ? UInt32(bn.trailingZeroBitCount) : 32
        return MLXArray([UInt32(bm), UInt32(bn), UInt32(sc), bmShift, bnShift, 0, 0, 0])
    }

    private static func resolveExplicitBlock(
        rows: Int,
        cols: Int,
        scaleShape: [Int],
        blockM: Int,
        blockN: Int,
        path: String
    ) throws(BasaltError) -> BlockFP8Layout {
        guard blockM > 0, blockN > 0, scaleShape.count == 2 else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "FP8 2D block scaling requires positive blockSize (\(blockM), \(blockN)) and 2D scale \(scaleShape)"
            )
        }
        let grid = try HFExternalQuantImporter.validatedBlockGrid(
            HFExternalQuantImporter.BlockGridSpec(
                m: rows, n: cols, sm: scaleShape[0], sn: scaleShape[1], br: blockM, bc: blockN, path: path
            )
        )
        guard grid.effBr <= Int(UInt32.max),
              grid.effBc <= Int(UInt32.max),
              scaleShape[1] <= Int(UInt32.max) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "FP8 2D block metadata (\(grid.effBr), \(grid.effBc), \(scaleShape[1])) exceeds UInt32 bounds"
            )
        }
        return BlockFP8Layout(
            rows: rows, cols: cols, blockM: grid.effBr, blockN: grid.effBc,
            scaleMode: .block2D, scaleRows: scaleShape[0], scaleCols: scaleShape[1], format: .e4m3fn
        )
    }

    private static func resolveUnblocked(
        rows: Int,
        cols: Int,
        scaleShape: [Int],
        path: String
    ) throws(BasaltError) -> BlockFP8Layout {
        let count = scaleShape.reduce(1, *)
        if count == 1 && !scaleShape.contains(0) {
            return BlockFP8Layout(
                rows: rows, cols: cols, blockM: 0, blockN: 0,
                scaleMode: .perTensor, scaleRows: 1, scaleCols: 1, format: .e4m3fn
            )
        }
        if (scaleShape.count == 1 && scaleShape[0] == rows)
            || (scaleShape.count == 2 && scaleShape[0] == rows && scaleShape[1] == 1) {
            return BlockFP8Layout(
                rows: rows, cols: cols, blockM: 0, blockN: 0,
                scaleMode: .perChannel, scaleRows: rows, scaleCols: 1, format: .e4m3fn
            )
        }
        guard scaleShape.count == 2, scaleShape[0] > 0, scaleShape[1] > 0 else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "incompatible FP8 scale shape \(scaleShape) for weight [\(rows), \(cols)]"
            )
        }
        let br = scaleShape[0] == 1 ? rows : max(1, (rows + scaleShape[0] - 1) / scaleShape[0])
        let bc = scaleShape[1] == 1 ? cols : max(1, (cols + scaleShape[1] - 1) / scaleShape[1])
        return try resolveExplicitBlock(
            rows: rows, cols: cols, scaleShape: scaleShape, blockM: br, blockN: bc, path: path
        )
    }
}

package struct BlockFP8DispatchInputs {
    package let weight: MLXArray
    package let scales: MLXArray
    package let bias: MLXArray?
    package let layout: BlockFP8Layout
    package let meta: MLXArray?

    package init(
        weight: MLXArray,
        scales: MLXArray,
        bias: MLXArray? = nil,
        layout: BlockFP8Layout,
        meta: MLXArray? = nil
    ) {
        self.weight = weight
        self.scales = scales
        self.bias = bias
        self.layout = layout
        self.meta = meta
    }
}

package enum BlockFP8MetalKernel {
    package static let maxGemvBatchRows = 8
    package static let kernelNames = [
        "basalt_block_fp8_gemv",
        "basalt_block_fp8_dequant",
    ]
    package static let supportedFloatDTypes: Set<DType> = [.float32, .float16, .bfloat16]

    private struct CounterState: Sendable {
        var gemvDispatches: UInt64 = 0
        var dequantDispatches: UInt64 = 0
        var fallbackDispatches: UInt64 = 0
        var lastFallbackReason: String?
    }

    private final class CounterBox: Sendable {
        let mutex = Mutex<CounterState>(CounterState())
    }

    private static let counters = CounterBox()
    @TaskLocal private static var scopedCounters: CounterBox?

    private static let gemvKernel = MLXFast.metalKernel(
        name: "basalt_block_fp8_gemv",
        inputNames: ["x", "w", "scales", "bias", "meta"],
        outputNames: ["out"],
        source: BlockFP8MetalMSL.gemvSource,
        header: BlockFP8MetalMSL.header,
        ensureRowContiguous: true
    )

    private static let dequantKernel = MLXFast.metalKernel(
        name: "basalt_block_fp8_dequant",
        inputNames: ["w", "scales", "meta"],
        outputNames: ["out"],
        source: BlockFP8MetalMSL.dequantSource,
        header: BlockFP8MetalMSL.header,
        ensureRowContiguous: true
    )

    private static func snapshotStatus(from box: CounterState) -> BlockFP8NativeKernelStatus {
        BlockFP8NativeKernelStatus(
            gpuAvailable: Device.defaultDevice() == .gpu,
            kernelsRegistered: kernelNames,
            gemvDispatches: box.gemvDispatches,
            dequantDispatches: box.dequantDispatches,
            fallbackDispatches: box.fallbackDispatches,
            lastFallbackReason: box.lastFallbackReason
        )
    }

    package static func nativeKernelStatus() -> BlockFP8NativeKernelStatus {
        (scopedCounters ?? counters).mutex.withLock { snapshotStatus(from: $0) }
    }

    package static func resetKernelStatus() {
        (scopedCounters ?? counters).mutex.withLock { $0 = CounterState() }
    }

    package static func withIsolatedMetrics<R>(
        _ body: () throws -> R
    ) rethrows -> (result: R, status: BlockFP8NativeKernelStatus) {
        let local = CounterBox()
        let result = try $scopedCounters.withValue(local) { try body() }
        return (result, local.mutex.withLock { snapshotStatus(from: $0) })
    }

    package static func withIsolatedMetrics<R>(
        _ body: () async throws -> R
    ) async rethrows -> (result: R, status: BlockFP8NativeKernelStatus) {
        let local = CounterBox()
        let result = try await $scopedCounters.withValue(local) { try await body() }
        return (result, local.mutex.withLock { snapshotStatus(from: $0) })
    }

    private static func gemvBatchRows(_ x: MLXArray, inputs: BlockFP8DispatchInputs) -> Int? {
        let layout = inputs.layout
        guard Device.defaultDevice() == .gpu,
              inputs.weight.dtype == .uint8,
              inputs.weight.shape == [layout.rows, layout.cols],
              inputs.scales.size == layout.scaleRows * layout.scaleCols,
              supportedFloatDTypes.contains(x.dtype),
              supportedFloatDTypes.contains(inputs.scales.dtype) else {
            return nil
        }
        guard x.ndim >= 1, x.dim(-1) == layout.cols, layout.rows > 0, layout.cols > 0 else {
            return nil
        }
        if let bias = inputs.bias {
            guard supportedFloatDTypes.contains(bias.dtype), bias.size == layout.rows else {
                return nil
            }
        }
        let batchRows = x.size / layout.cols
        return (batchRows >= 1 && batchRows <= maxGemvBatchRows) ? batchRows : nil
    }

    package static func gemv(_ x: MLXArray, inputs: BlockFP8DispatchInputs) -> MLXArray? {
        guard let batchRows = gemvBatchRows(x, inputs: inputs) else { return nil }
        let layout = inputs.layout
        let flatScales = inputs.scales.ndim == 1 ? inputs.scales : inputs.scales.reshaped([-1])
        let biasBuf = inputs.bias.map { $0.ndim == 1 ? $0 : $0.reshaped([-1]) } ?? flatScales
        let meta = inputs.meta ?? layout.makeMetaArray()
        let numTGY = (layout.rows + 7) / 8
        let out = gemvKernel(
            [x.reshaped([batchRows, layout.cols]), inputs.weight, flatScales, biasBuf, meta],
            template: [
                ("T", x.dtype),
                ("M", batchRows),
                ("SCALE_MODE", layout.scaleMode.rawValue),
                ("HAS_BIAS", inputs.bias != nil ? 1 : 0),
                ("VEC16", layout.isVec16Eligible ? 1 : 0),
                ("FMT", layout.format.templateCode),
            ],
            grid: (32, numTGY * 4, 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[batchRows, layout.rows]],
            outputDTypes: [x.dtype]
        )[0]
        return out.reshaped(Array(x.shape.dropLast()) + [layout.rows])
    }

    private static func canRunDequant(
        _ inputs: BlockFP8DispatchInputs,
        outputDType: DType
    ) -> Bool {
        let layout = inputs.layout
        guard Device.defaultDevice() == .gpu,
              layout.rows > 0,
              layout.cols > 0,
              inputs.weight.dtype == .uint8,
              inputs.weight.shape == [layout.rows, layout.cols] else {
            return false
        }
        return inputs.scales.size == layout.scaleRows * layout.scaleCols
            && supportedFloatDTypes.contains(outputDType)
            && supportedFloatDTypes.contains(inputs.scales.dtype)
    }

    package static func dequantize(
        _ inputs: BlockFP8DispatchInputs,
        outputDType: DType
    ) -> MLXArray? {
        guard canRunDequant(inputs, outputDType: outputDType) else { return nil }
        let layout = inputs.layout
        let flatScales = inputs.scales.ndim == 1 ? inputs.scales : inputs.scales.reshaped([-1])
        let meta = inputs.meta ?? layout.makeMetaArray()
        let gridX = layout.isVec16Eligible ? (layout.cols / 16) : layout.cols
        let tgX = min(256, max(1, gridX))
        let tgY = min(max(1, 256 / tgX), max(1, layout.rows))
        return dequantKernel(
            [inputs.weight, flatScales, meta],
            template: [
                ("T", outputDType),
                ("SCALE_MODE", layout.scaleMode.rawValue),
                ("VEC16", layout.isVec16Eligible ? 1 : 0),
                ("FMT", layout.format.templateCode),
            ],
            grid: (gridX, layout.rows, 1),
            threadGroup: (tgX, tgY, 1),
            outputShapes: [[layout.rows, layout.cols]],
            outputDTypes: [outputDType]
        )[0]
    }
}

extension BlockFP8MetalKernel {
    package static func dequantizeStockMLX(
        _ inputs: BlockFP8DispatchInputs,
        outputDType: DType
    ) -> MLXArray {
        let blockSize = inputs.layout.scaleMode == .block2D
            ? HFWeightBlockSize(rows: inputs.layout.blockM, cols: inputs.layout.blockN)
            : nil
        if let deq = try? HFExternalQuantImporter.dequantizeStandaloneFP8E4M3(
            inputs.weight,
            scaleInv: inputs.scales,
            blockSize: blockSize,
            fmt: inputs.layout.format.hfFormatName,
            dtype: outputDType
        ) {
            return deq
        }
        let decoded = inputs.layout.format == .e5m2
            ? MLXArray(HFExternalQuantImporter.e5m2FloatLUT)
                .take(inputs.weight.asType(.int32).flattened(), axis: 0)
                .reshaped(inputs.weight.shape)
            : MLX.fromFP8(inputs.weight, dtype: .float32)
        return (decoded * inputs.scales.asType(.float32)).asType(outputDType)
    }

    package static func matmul(
        _ x: MLXArray,
        inputs: BlockFP8DispatchInputs,
        training: Bool = false
    ) -> MLXArray {
        let leading = x.ndim > 0 ? Array(x.shape.dropLast()) : []
        guard x.ndim >= 1, x.size > 0, inputs.layout.rows > 0, inputs.layout.cols > 0 else {
            return MLXArray.zeros(leading + [max(0, inputs.layout.rows)], dtype: x.dtype)
        }
        let batchRows = x.size / max(1, x.dim(-1))
        if let reason = fallbackReason(x: x, inputs: inputs, training: training) {
            recordFallback(reason)
            return fallbackMatmul(x, inputs: inputs)
        }
        if batchRows <= maxGemvBatchRows, let y = gemv(x, inputs: inputs) {
            counters.mutex.withLock { $0.gemvDispatches &+= 1 }
            scopedCounters?.mutex.withLock { $0.gemvDispatches &+= 1 }
            return y
        }
        if let wDense = dequantize(inputs, outputDType: x.dtype) {
            counters.mutex.withLock { $0.dequantDispatches &+= 1 }
            scopedCounters?.mutex.withLock { $0.dequantDispatches &+= 1 }
            if let bias = inputs.bias {
                return addMM(bias.asType(x.dtype), x, wDense.T)
            }
            return MLX.matmul(x, wDense.T)
        }
        recordFallback("Metal block FP8 kernel unavailable for input shape")
        return fallbackMatmul(x, inputs: inputs)
    }

    private static func fallbackReason(
        x: MLXArray,
        inputs: BlockFP8DispatchInputs,
        training: Bool
    ) -> String? {
        if training { return "training mode uses differentiable stock MLX graph" }
        if Device.defaultDevice() != .gpu { return "CPU device uses stock MLX graph" }
        if inputs.weight.dtype != .uint8 { return "weight dtype is not uint8" }
        if !supportedFloatDTypes.contains(x.dtype) { return "unsupported activation dtype \(x.dtype)" }
        if !supportedFloatDTypes.contains(inputs.scales.dtype) { return "unsupported scale dtype \(inputs.scales.dtype)" }
        if let bias = inputs.bias, (!supportedFloatDTypes.contains(bias.dtype) || bias.size != inputs.layout.rows) {
            return "unsupported bias dtype or shape for Metal block FP8 kernel"
        }
        if inputs.weight.shape != [inputs.layout.rows, inputs.layout.cols]
            || inputs.scales.size != inputs.layout.scaleRows * inputs.layout.scaleCols {
            return "weight or scale shape mismatch"
        }
        if x.dim(-1) != inputs.layout.cols { return "input width mismatch" }
        return nil
    }

    private static func recordFallback(_ reason: String) {
        counters.mutex.withLock { box in
            box.fallbackDispatches &+= 1
            box.lastFallbackReason = reason
        }
        scopedCounters?.mutex.withLock { box in
            box.fallbackDispatches &+= 1
            box.lastFallbackReason = reason
        }
    }

    private static func fallbackMatmul(_ x: MLXArray, inputs: BlockFP8DispatchInputs) -> MLXArray {
        let hasF64 = x.dtype == .float64 || inputs.scales.dtype == .float64 || inputs.bias?.dtype == .float64
        let run = {
            let computeDType: DType = x.dtype.isFloatingPoint ? x.dtype : .float32
            let wDense = dequantizeStockMLX(inputs, outputDType: computeDType)
            let xCast = x.dtype == computeDType ? x : x.asType(computeDType)
            var y = MLX.matmul(xCast, wDense.T)
            if let bias = inputs.bias {
                y = y + bias.asType(computeDType)
            }
            return x.dtype == computeDType ? y : y.asType(x.dtype)
        }
        return (Device.defaultDevice() == .gpu && hasF64) ? Device.withDefaultDevice(.cpu, run) : run()
    }
}
