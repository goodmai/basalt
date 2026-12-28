import BasaltCore
import Foundation
import Metal
import MLX
import Synchronization

package struct GGUFGlimmerTelemetry: Sendable, Equatable {
    package var q8_0DecodeHits: UInt64 = 0
    package var q8_0VerifyHits: UInt64 = 0
    package var q4KVerifyHits: UInt64 = 0
    package var q4KPairedDecodeHits: UInt64 = 0
    package var q4KPairedVerifyHits: UInt64 = 0
    package var q4KRegisterHits: UInt64 = 0
    package var q4KMatrixHits: UInt64 = 0
    package var q6KVerifyHits: UInt64 = 0
    package var q4_0VerifyHits: UInt64 = 0
    package var iq4XSHits: UInt64 = 0
    package var apple9PrefillHits: UInt64 = 0
    package var fallbackHits: UInt64 = 0

    package init() {}
}

package enum GGUFGlimmerFastKernels {
    package static let verifyRows = 1 ... 16
    package static let verifyTypes: Set<GGMLType> = [.q8_0, .q4K, .q6K, .q4_0, .iq4XS]
    package static let apple9PrefillTypes: Set<GGMLType> = [.q8_0, .q4K, .q4_0, .q6K, .iq4XS]
    package static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]

    private final class TelemetryBox: Sendable {
        let mutex = Mutex<GGUFGlimmerTelemetry>(GGUFGlimmerTelemetry())
        let registry: NativeKernelStatusRegistry

        init(registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry()) {
            self.registry = registry
        }
    }

    private static let globalTelemetry = TelemetryBox(registry: .shared)
    @TaskLocal private static var scopedTelemetry: TelemetryBox?
    @TaskLocal package static var forceApple9Override: Bool?

    private static let appleFamilies: (nine: Bool, ten: Bool) = {
        guard let device = MTLCreateSystemDefaultDevice() else { return (false, false) }
        return (device.supportsFamily(.apple9), device.supportsFamily(.apple10))
    }()

    package static var supportsPairedDecode: Bool { isApple9OrNewer() && !appleFamilies.ten }

    private static let fastDecodeKernel = MLXFast.metalKernel(
        name: "gguf_glimmer_fast_decode",
        inputNames: ["x", "w", "meta"],
        outputNames: ["out"],
        source: GGUFGlimmerFastMSL.fastDecodeSource,
        header: GGUFGlimmerFastMSL.header,
        ensureRowContiguous: true
    )

    private static let verifyGemmKernel = MLXFast.metalKernel(
        name: "gguf_glimmer_verify_gemm",
        inputNames: ["x", "w", "meta"],
        outputNames: ["out"],
        source: GGUFGlimmerFastMSL.verifyGemmSource,
        header: GGUFGlimmerFastMSL.header,
        ensureRowContiguous: true
    )

    private static let apple9PrefillKernel = MLXFast.metalKernel(
        name: "gguf_glimmer_apple9_prefill_gemm",
        inputNames: ["x", "w", "meta"],
        outputNames: ["out"],
        source: GGUFGlimmerFastMSL.apple9PrefillGemmSource,
        header: GGUFGlimmerFastMSL.header,
        ensureRowContiguous: true
    )

    package static func isApple9OrNewer() -> Bool {
        forceApple9Override ?? appleFamilies.nine
    }

    package static func supportsVerify(_ type: GGMLType) -> Bool {
        verifyTypes.contains(type)
    }

    package static func supportsApple9Prefill(_ type: GGMLType, rows: Int) -> Bool {
        rows > verifyRows.upperBound && apple9PrefillTypes.contains(type) && isApple9OrNewer()
    }

    package static func telemetrySnapshot() -> GGUFGlimmerTelemetry {
        (scopedTelemetry ?? globalTelemetry).mutex.withLock { $0 }
    }

    package static func withTelemetryScope<R>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () throws -> R
    ) rethrows -> (result: R, telemetry: GGUFGlimmerTelemetry) {
        let local = TelemetryBox(registry: registry)
        let result = try $scopedTelemetry.withValue(local) { try body() }
        return (result, local.mutex.withLock { $0 })
    }

    package static func withTelemetryScope<R>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () async throws -> R
    ) async rethrows -> (result: R, telemetry: GGUFGlimmerTelemetry) {
        let local = TelemetryBox(registry: registry)
        let result = try await $scopedTelemetry.withValue(local) { try await body() }
        return (result, local.mutex.withLock { $0 })
    }

    static func recordFallback() {
        record { $0.fallbackHits += 1 }
    }

    package static func dispatch(_ x2d: MLXArray, packed: MLXArray, type: GGMLType) -> MLXArray? {
        guard verifyTypes.contains(type) || apple9PrefillTypes.contains(type) else { return nil }
        guard let dims = validatedDims(x2d: x2d, packed: packed, type: type) else {
            recordFallback()
            return nil
        }
        if verifyRows.contains(dims.rows) {
            return runVerify(x2d: x2d, packed: packed, type: type, dims: dims)
        }
        if supportsApple9Prefill(type, rows: dims.rows) {
            return runApple9Prefill(x2d: x2d, packed: packed, type: type, dims: dims)
        }
        recordFallback()
        return nil
    }

    package static func dispatchVerify(_ x2d: MLXArray, packed: MLXArray, type: GGMLType) -> MLXArray? {
        guard verifyTypes.contains(type) else { return nil }
        guard let dims = validatedDims(x2d: x2d, packed: packed, type: type), verifyRows.contains(dims.rows) else {
            recordFallback()
            return nil
        }
        return runVerify(x2d: x2d, packed: packed, type: type, dims: dims)
    }

    package static func dispatchApple9Prefill(_ x2d: MLXArray, packed: MLXArray, type: GGMLType) -> MLXArray? {
        guard apple9PrefillTypes.contains(type) else { return nil }
        guard let dims = validatedDims(x2d: x2d, packed: packed, type: type),
              supportsApple9Prefill(type, rows: dims.rows)
        else {
            recordFallback()
            return nil
        }
        return runApple9Prefill(x2d: x2d, packed: packed, type: type, dims: dims)
    }

    package static func linear(_ x: MLXArray, packed: MLXArray, type: GGMLType) -> MLXArray {
        let outputs = packed.ndim > 0 ? packed.dim(0) : 0
        let columns = x.ndim > 0 ? x.dim(-1) : 0
        let outShape = (x.ndim > 0 ? Array(x.shape.dropLast()) : []) + [outputs]
        guard x.ndim >= 1, outputs > 0, columns > 0, x.size > 0 else {
            return MLXArray.zeros(outShape, dtype: x.dtype)
        }
        let rows = x.size / columns
        let x2d = x.reshaped(rows, columns)
        if let fast = dispatch(x2d, packed: packed, type: type) {
            return fast.reshaped(outShape)
        }
        if Device.defaultDevice() != .gpu, x.dtype == .bfloat16 || x.dtype == .float16 {
            return GGUFKernels.matmul(x.asType(.float32), packed, type: type, columns: columns).asType(x.dtype)
        }
        return GGUFKernels.matmul(x, packed, type: type, columns: columns)
    }
}

extension GGUFGlimmerFastKernels {
    private struct ValidatedDims {
        let rows: Int
        let columns: Int
        let outputs: Int
    }

    private static func record(_ update: (inout GGUFGlimmerTelemetry) -> Void) {
        (scopedTelemetry ?? globalTelemetry).mutex.withLock { update(&$0) }
    }

    private static func validatedDims(x2d: MLXArray, packed: MLXArray, type: GGMLType) -> ValidatedDims? {
        guard Device.defaultDevice() == .gpu,
              x2d.ndim == 2,
              packed.ndim == 2,
              packed.dtype == .uint8,
              supportedDTypes.contains(x2d.dtype)
        else { return nil }
        let rows = x2d.dim(0)
        let columns = x2d.dim(1)
        let outputs = packed.dim(0)
        let (be, bb) = type.block
        guard rows > 0, columns > 0, outputs > 0,
              be >= 32, columns.isMultiple(of: be),
              rows <= Int(UInt32.max), columns <= Int(UInt32.max), outputs <= Int(UInt32.max)
        else { return nil }
        let expectedRowBytes = (columns / be) * bb
        guard packed.dim(1) == expectedRowBytes else { return nil }
        let groups8 = (outputs + 7) / 8
        let nTiles = (outputs + 31) / 32
        let mTiles = (rows + 31) / 32
        guard groups8 <= Int(Int32.max) / 4,
              nTiles <= Int(Int32.max) / 128,
              mTiles <= Int(Int32.max)
        else { return nil }
        let (_, byteOverflow) = UInt64(outputs).multipliedReportingOverflow(by: UInt64(expectedRowBytes))
        guard !byteOverflow else { return nil }
        return ValidatedDims(rows: rows, columns: columns, outputs: outputs)
    }

    private static func makeMeta(_ dims: ValidatedDims) -> MLXArray {
        MLXArray([
            UInt32(dims.rows), UInt32(dims.outputs), UInt32(dims.columns),
            0, 0, 0, 0, 0,
        ])
    }

    private static func runVerify(
        x2d: MLXArray, packed: MLXArray, type: GGMLType, dims: ValidatedDims
    ) -> MLXArray {
        let paired = dims.rows <= 2 && type == .q4K && supportsPairedDecode
        recordNativeHit(type, pairedRows: paired ? dims.rows : 0)
        let xClean = contiguous(x2d)
        let wClean = contiguous(packed)
        let meta = makeMeta(dims)
        if paired { return runPairedDecode(xClean, wClean, meta, dims) }
        if dims.rows == 1 {
            if type == .q8_0 {
                record { $0.q8_0DecodeHits += 1 }
            } else {
                recordVerifyHit(type: type)
            }
            let groups = (dims.outputs + 15) / 16
            return fastDecodeKernel(
                [xClean, wClean, meta],
                template: [
                    ("Q", Int(type.rawValue)),
                    ("BE", type.block.elements),
                    ("BB", type.block.bytes),
                    ("T", xClean.dtype),
                ],
                grid: (32, 4 * groups, 1),
                threadGroup: (32, 4, 1),
                outputShapes: [[1, dims.outputs]],
                outputDTypes: [xClean.dtype]
            )[0]
        }
        if type == .q4K, isApple9OrNewer() {
            return runQ4K(xClean, wClean, meta, dims)
        }
        recordVerifyHit(type: type)
        let groups = (dims.outputs + 15) / 16
        return verifyGemmKernel(
            [xClean, wClean, meta],
            template: [
                ("Q", Int(type.rawValue)),
                ("BE", type.block.elements),
                ("BB", type.block.bytes),
                ("T", xClean.dtype),
            ],
            grid: (32, 4 * groups, 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[dims.rows, dims.outputs]],
            outputDTypes: [xClean.dtype]
        )[0]
    }

    private static func recordNativeHit(_ type: GGMLType, pairedRows: Int = 0) {
        let registry = (scopedTelemetry ?? globalTelemetry).registry
        let name = switch pairedRows {
        case 1: "gguf_glimmer_q4k_paired_decode"
        case 2: "gguf_glimmer_q4k_paired_verify"
        default: "gguf_glimmer_\(type.rawValue)"
        }
        registry.recordKernelHit(name, category: "gguf", uses64BitOffsets: true)
    }

    private static func recordVerifyHit(type: GGMLType) {
        record { state in
            switch type {
            case .q8_0:
                state.q8_0VerifyHits += 1
            case .q4K:
                state.q4KVerifyHits += 1
            case .q6K:
                state.q6KVerifyHits += 1
            case .q4_0:
                state.q4_0VerifyHits += 1
            case .iq4XS:
                state.iq4XSHits += 1
            default:
                break
            }
        }
    }

    private static func runApple9Prefill(
        x2d: MLXArray, packed: MLXArray, type: GGMLType, dims: ValidatedDims
    ) -> MLXArray {
        recordNativeHit(type)
        record { $0.apple9PrefillHits += 1 }
        let xClean = contiguous(x2d)
        let wClean = contiguous(packed)
        let meta = makeMeta(dims)
        let nTiles = (dims.outputs + 31) / 32
        let mTiles = (dims.rows + 31) / 32
        return apple9PrefillKernel(
            [xClean, wClean, meta],
            template: [
                ("Q", Int(type.rawValue)),
                ("BE", type.block.elements),
                ("BB", type.block.bytes),
                ("HALF_MMA", xClean.dtype != .float32),
                ("T", xClean.dtype),
            ],
            grid: (128 * nTiles, mTiles, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[dims.rows, dims.outputs]],
            outputDTypes: [xClean.dtype]
        )[0]
    }
}

extension GGUFGlimmerFastKernels {
    private static let q4KRegisterKernel = MLXFast.metalKernel(
        name: "gguf_glimmer_q4k_verify_registers",
        inputNames: ["x", "w", "meta"],
        outputNames: ["out"],
        source: GGUFGlimmerFastMSL.q4KRegisterSource,
        header: GGUFGlimmerFastMSL.header,
        ensureRowContiguous: true
    )

    private static let q4KMatrixKernel = MLXFast.metalKernel(
        name: "gguf_glimmer_q4k_verify_matrix",
        inputNames: ["x", "w", "meta"],
        outputNames: ["out"],
        source: GGUFGlimmerFastMSL.q4KMatrixSource,
        header: GGUFGlimmerFastMSL.header,
        ensureRowContiguous: true
    )

    private static func runQ4K(
        _ x: MLXArray, _ weights: MLXArray, _ meta: MLXArray, _ dims: ValidatedDims
    ) -> MLXArray {
        let m = dims.rows
        let n = dims.outputs
        let small = n <= 256
        if m <= 4 || (m <= 8 && small) {
            let mr = m <= 2 ? 2 : (m <= 4 ? 4 : 8)
            let nr = m <= 4 && !small ? 4 : 2
            let groups = (n + 4 * nr - 1) / (4 * nr)
            record { state in
                state.q4KVerifyHits += 1
                state.q4KRegisterHits += 1
            }
            return q4KRegisterKernel(
                [x, weights, meta],
                template: [("T", x.dtype), ("MR", mr), ("NR", nr)],
                grid: (32, 4 * groups, 1),
                threadGroup: (32, 4, 1),
                outputShapes: [[m, n]],
                outputDTypes: [x.dtype]
            )[0]
        }
        record { state in
            state.q4KVerifyHits += 1
            state.q4KMatrixHits += 1
        }
        return q4KMatrixKernel(
            [x, weights, meta],
            template: [
                ("T", x.dtype),
                ("MR", m <= 8 ? 8 : 16),
                ("HALF_MMA", x.dtype == .bfloat16),
            ],
            grid: (128 * ((n + 31) / 32), 1, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[m, n]],
            outputDTypes: [x.dtype]
        )[0]
    }
}

extension GGUFGlimmerFastKernels {
    private static let pairedDecodeKernel = MLXFast.metalKernel(
        name: "gguf_glimmer_q4k_paired_decode",
        inputNames: ["x", "w", "meta"],
        outputNames: ["out"],
        source: GGUFGlimmerFastMSL.q4KPairedDecodeSource,
        header: GGUFGlimmerFastMSL.header,
        ensureRowContiguous: true
    )

    private static func runPairedDecode(
        _ x: MLXArray, _ weights: MLXArray, _ meta: MLXArray, _ dims: ValidatedDims
    ) -> MLXArray {
        record { state in
            state.q4KVerifyHits += 1
            if dims.rows == 1 { state.q4KPairedDecodeHits += 1 }
            else { state.q4KPairedVerifyHits += 1 }
        }
        let rowsPerLane = dims.rows == 1 ? 4 : 2
        let rowsPerGroup = 4 * rowsPerLane
        let groups = (dims.outputs + rowsPerGroup - 1) / rowsPerGroup
        return pairedDecodeKernel(
            [x, weights, meta],
            template: [("T", x.dtype), ("MR", dims.rows)],
            grid: (32, 4 * groups, 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[dims.rows, dims.outputs]],
            outputDTypes: [x.dtype]
        )[0]
    }
}
