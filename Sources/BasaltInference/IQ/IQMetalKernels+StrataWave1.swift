import BasaltCore
import Foundation
import MLX
import Synchronization

public struct IQMatmulDims: Sendable, Equatable {
    public let rows: Int
    public let columns: Int
    public let outputs: Int

    public init(rows: Int, columns: Int, outputs: Int) {
        (self.rows, self.columns, self.outputs) = (rows, columns, outputs)
    }
}

public struct IQHeadStrides: Sendable, Equatable {
    public let wBytes: Int
    public let xElems: Int
    public let yElems: Int

    public init(wBytes: Int, xElems: Int, yElems: Int) {
        (self.wBytes, self.xElems, self.yElems) = (wBytes, xElems, yElems)
    }
}

private enum IQWave1Kernels {
    struct PairKey: Hashable, Sendable {
        let gate: GGMLType
        let up: GGMLType
    }

    static let preparedKernels: [GGMLType: MLXFast.MLXFastKernel] = Dictionary(
        uniqueKeysWithValues: IQMetalKernels.supportedTypes.map { type in
            (
                type,
                MLXFast.metalKernel(
                    name: "iq_prep_matvec_\(type.name)",
                    inputNames: ["xp", "s16", "w"],
                    outputNames: ["out"],
                    source: IQMetalShaders.preparedMatvecSource(for: type),
                    header: IQMetalShaders.header(for: type)
                )
            )
        }
    )

    static let q8StreamKernel = MLXFast.metalKernel(
        name: "iq_q8_stream_gemv",
        inputNames: ["x", "w"],
        outputNames: ["out"],
        source: IQMetalShaders.q8StreamSource,
        header: IQMetalShaders.header(for: .q8_0)
    )

    static let catKernels: [GGMLType: MLXFast.MLXFastKernel] = Dictionary(
        uniqueKeysWithValues: IQMetalKernels.supportedTypes.map { type in
            (
                type,
                MLXFast.metalKernel(
                    name: "iq_gemv_cat_\(type.name)",
                    inputNames: ["x", "w1", "w2"],
                    outputNames: ["y1", "y2"],
                    source: IQMetalShaders.gemvCatSource(for: type),
                    header: IQMetalShaders.header(for: type)
                )
            )
        }
    )

    static let mmaKernels: [GGMLType: MLXFast.MLXFastKernel] = Dictionary(
        uniqueKeysWithValues: IQMetalKernels.supportedTypes.map { type in
            (
                type,
                MLXFast.metalKernel(
                    name: "iq_gemv_mma_\(type.name)",
                    inputNames: ["x", "w"],
                    outputNames: ["out"],
                    source: IQMetalShaders.gemvMMASource(for: type),
                    header: IQMetalShaders.mmaHeader(for: type)
                )
            )
        }
    )

    private static let pairCache = Mutex<[PairKey: MLXFast.MLXFastKernel]>([:])

    static func pairKernel(gateType: GGMLType, upType: GGMLType) -> MLXFast.MLXFastKernel {
        let key = PairKey(gate: gateType, up: upType)
        return pairCache.withLock { cache in
            if let existing = cache[key] { return existing }
            let kernel = MLXFast.metalKernel(
                name: "iq_gemv_pair_\(gateType.name)_\(upType.name)",
                inputNames: ["x", "wg", "wu"],
                outputNames: ["out"],
                source: IQMetalShaders.gemvPairSource(gateType: gateType, upType: upType),
                header: IQMetalShaders.gemvPairHeader(gateType: gateType, upType: upType)
            )
            cache[key] = kernel
            return kernel
        }
    }
}

extension IQMetalKernels {
    static func dispatchQ8Stream(
        _ x: MLXArray, packed: MLXArray, dims: IQMatmulDims,
        headCount: Int = 1, headStrides: IQHeadStrides? = nil
    ) -> MLXArray {
        let strides = headStrides ?? IQHeadStrides(wBytes: 0, xElems: 0, yElems: 0)
        let sg = 4
        let nr = 2
        let groups = (dims.outputs + sg * nr - 1) / (sg * nr)
        let outShape = headCount > 1 ? [headCount, dims.rows, dims.outputs] : [dims.rows, dims.outputs]
        return IQWave1Kernels.q8StreamKernel(
            [x, packed],
            template: [
                ("K", dims.columns), ("M", dims.rows), ("T", x.dtype),
                ("HAS_HEADS", headCount > 1), ("HEAD_X", strides.xElems),
                ("HEAD_W", strides.wBytes), ("HEAD_Y", strides.yElems),
            ],
            grid: (32, sg * groups, headCount),
            threadGroup: (32, sg, 1),
            outputShapes: [outShape],
            outputDTypes: [x.dtype]
        )[0]
    }

    static func dispatchSmallMMMA(
        _ x: MLXArray, packed: MLXArray, type: GGMLType, dims: IQMatmulDims
    ) -> MLXArray {
        dispatchSmallMMMAPerHead(x, packed: packed, type: type, dims: dims, headCount: 1, headStrides: nil)
    }

    static func dispatchSmallMMMAPerHead(
        _ x: MLXArray, packed: MLXArray, type: GGMLType,
        dims: IQMatmulDims, headCount: Int, headStrides: IQHeadStrides?
    ) -> MLXArray {
        guard let kernel = IQWave1Kernels.mmaKernels[type] else {
            return cpuMatmul(x, packed, type: type)
        }
        let strides = headStrides ?? IQHeadStrides(wBytes: 0, xElems: 0, yElems: 0)
        let groups = (dims.outputs + 15) / 16
        let outShape = headCount > 1 ? [headCount, dims.rows, dims.outputs] : [dims.rows, dims.outputs]
        return kernel(
            [x, packed],
            template: [
                ("K", dims.columns), ("BE", type.block.elements), ("BB", type.block.bytes),
                ("M", dims.rows), ("T", x.dtype),
                ("HAS_HEADS", headCount > 1), ("HEAD_X", strides.xElems),
                ("HEAD_W", strides.wBytes), ("HEAD_Y", strides.yElems),
            ],
            grid: (32, 2 * groups, headCount),
            threadGroup: (32, 2, 1),
            outputShapes: [outShape],
            outputDTypes: [x.dtype]
        )[0]
    }

    package static func matvecPrepared(
        _ prepared: IQPreparedActivations, _ packed: MLXArray, type: GGMLType, useMetal: Bool = true
    ) -> MLXArray {
        let outputs = packed.dim(0)
        let columns = prepared.columns
        guard prepared.tokens == 1, outputs > 0, columns > 0 else {
            return MLXArray.zeros([prepared.tokens, max(0, outputs)], dtype: prepared.originalDType)
        }
        let plane = prepared.plane(for: type).reshaped(1, columns)
        guard useMetal, Device.defaultDevice() == .gpu,
              validGeometry(packed, columns: columns, dtype: .float32, type: type),
              gridFits(outputs),
              let kernel = IQWave1Kernels.preparedKernels[type]
        else {
            let raw = prepared.xp[0].reshaped(prepared.tokens, columns).asType(prepared.originalDType)
            return matvec(raw, packed, type: type)
        }
        let s16Raw = contiguous(prepared.s16).reshaped(-1)
        let s16Safe = s16Raw.size < 8
            ? concatenated([s16Raw, MLXArray.zeros([8 - s16Raw.size], dtype: .float32)], axis: 0)
            : s16Raw
        let groups = (outputs + 7) / 8
        let out = kernel(
            [plane, s16Safe, packed],
            template: [
                ("K", columns), ("BE", type.block.elements), ("BB", type.block.bytes),
                ("T", prepared.originalDType),
            ],
            grid: (32, 2 * groups, 1),
            threadGroup: (32, 2, 1),
            outputShapes: [[1, outputs]],
            outputDTypes: [prepared.originalDType]
        )[0]
        return out
    }
}

extension IQMetalKernels {
    package static func fusedGateUpSwiGLU(
        x: MLXArray, gate: MLXArray, gateType: GGMLType, up: MLXArray, upType: GGMLType, useMetal: Bool = true
    ) -> MLXArray {
        let columns = x.ndim > 0 ? x.dim(-1) : 0
        let rows = columns > 0 ? x.size / columns : 0
        let outputs = gate.ndim == 2 ? gate.dim(0) : 0
        let leading = x.ndim > 1 ? Array(x.shape.dropLast()) : []
        let x2d = x.ndim == 2 ? x : x.reshaped(rows, columns)
        guard useMetal, Device.defaultDevice() == .gpu,
              rows >= 1, rows <= 8, outputs > 0, columns > 0, up.dim(0) == outputs,
              supports(gateType), supports(upType),
              validGeometry(gate, columns: columns, dtype: x2d.dtype, type: gateType),
              validGeometry(up, columns: columns, dtype: x2d.dtype, type: upType)
        else {
            let g = matvecOrSmallM(x2d, gate, type: gateType).asType(.float32)
            let u = matvecOrSmallM(x2d, up, type: upType).asType(.float32)
            return ((g / (Float(1.0) + exp(-g))) * u).asType(x.dtype).reshaped(leading + [outputs])
        }
        let kernel = IQWave1Kernels.pairKernel(gateType: gateType, upType: upType)
        let groups = (outputs + 3) / 4
        let out = kernel(
            [x2d, gate, up],
            template: [
                ("K", columns), ("M", rows), ("T", x2d.dtype),
                ("BE_G", gateType.block.elements), ("BB_G", gateType.block.bytes),
                ("BE_U", upType.block.elements), ("BB_U", upType.block.bytes),
            ],
            grid: (32, 4 * groups, 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[rows, outputs]],
            outputDTypes: [x2d.dtype]
        )[0]
        return out.reshaped(leading + [outputs])
    }

    package static func concatenatedMatvec(
        x: MLXArray, w1: MLXArray, w2: MLXArray, type: GGMLType, useMetal: Bool = true
    ) -> (MLXArray, MLXArray) {
        let columns = x.ndim > 0 ? x.dim(-1) : 0
        let rows = columns > 0 ? x.size / columns : 0
        let n1 = w1.ndim == 2 ? w1.dim(0) : 0
        let n2 = w2.ndim == 2 ? w2.dim(0) : 0
        let leading = x.ndim > 1 ? Array(x.shape.dropLast()) : []
        let x2d = x.ndim == 2 ? x : x.reshaped(rows, columns)
        guard useMetal, Device.defaultDevice() == .gpu,
              rows >= 1, rows <= 8, n1 > 0, n2 > 0, columns > 0,
              let kernel = IQWave1Kernels.catKernels[type],
              validGeometry(w1, columns: columns, dtype: x2d.dtype, type: type),
              validGeometry(w2, columns: columns, dtype: x2d.dtype, type: type)
        else {
            return (
                matvecOrSmallM(x2d, w1, type: type).reshaped(leading + [n1]),
                matvecOrSmallM(x2d, w2, type: type).reshaped(leading + [n2])
            )
        }
        let groups = (n1 + n2 + 7) / 8
        let out = kernel(
            [x2d, w1, w2],
            template: [
                ("K", columns), ("BE", type.block.elements), ("BB", type.block.bytes),
                ("M", rows), ("T", x2d.dtype),
            ],
            grid: (32, 2 * groups, 1),
            threadGroup: (32, 2, 1),
            outputShapes: [[rows, n1], [rows, n2]],
            outputDTypes: [x2d.dtype, x2d.dtype]
        )
        return (out[0].reshaped(leading + [n1]), out[1].reshaped(leading + [n2]))
    }

    package static func batchedPerHeadMatvec(
        x: MLXArray, packed: MLXArray, type: GGMLType,
        headStrides: IQHeadStrides? = nil, useMetal: Bool = true
    ) -> MLXArray {
        guard x.ndim == 3, packed.ndim == 3, x.dim(0) == packed.dim(0) else {
            return MLXArray.zeros([0], dtype: x.dtype)
        }
        let (heads, rows, columns) = (x.dim(0), x.dim(1), x.dim(2))
        let outputs = packed.dim(1)
        let rowBytes = packed.dim(2)
        guard useMetal, Device.defaultDevice() == .gpu, heads > 0, rows >= 1, rows <= 8,
              outputs > 0, columns > 0, supportedTypes.contains(type),
              validGeometry(packed[0], columns: columns, dtype: x.dtype, type: type)
        else {
            let parts = (0 ..< heads).map { h in matvecOrSmallM(x[h], packed[h], type: type) }
            return stacked(parts, axis: 0)
        }
        let strides = headStrides ?? IQHeadStrides(wBytes: outputs * rowBytes, xElems: rows * columns, yElems: rows * outputs)
        let dims = IQMatmulDims(rows: rows, columns: columns, outputs: outputs)
        if rows >= 4 && columns.isMultiple(of: 128) {
            return dispatchSmallMMMAPerHead(
                contiguous(x), packed: contiguous(packed), type: type,
                dims: dims, headCount: heads, headStrides: strides
            )
        }
        if type == .q8_0 {
            return dispatchQ8Stream(
                contiguous(x), packed: contiguous(packed),
                dims: dims, headCount: heads, headStrides: strides
            )
        }
        guard let entry = kernelEntry(for: type) else {
            let parts = (0 ..< heads).map { h in matvecOrSmallM(x[h], packed[h], type: type) }
            return stacked(parts, axis: 0)
        }
        let groups = (outputs + 7) / 8
        let baseTemplate: [(String, any KernelTemplateArg)] = [
            ("K", columns), ("BE", type.block.elements), ("BB", type.block.bytes), ("T", x.dtype),
            ("HAS_HEADS", true), ("HEAD_X", strides.xElems), ("HEAD_W", strides.wBytes), ("HEAD_Y", strides.yElems),
            ("USE_CTAB", defaultUseConstantLUT(for: type)),
        ]
        if rows == 1 {
            return entry.matvec(
                [contiguous(x), contiguous(packed)], template: baseTemplate,
                grid: (32, 2 * groups, heads), threadGroup: (32, 2, 1),
                outputShapes: [[heads, 1, outputs]], outputDTypes: [x.dtype]
            )[0]
        }
        return entry.smallM(
            [contiguous(x), contiguous(packed)], template: baseTemplate + [("M", rows)],
            grid: (32, 2 * groups, heads), threadGroup: (32, 2, 1),
            outputShapes: [[heads, rows, outputs]], outputDTypes: [x.dtype]
        )[0]
    }

    private static func matvecOrSmallM(_ x: MLXArray, _ packed: MLXArray, type: GGMLType) -> MLXArray {
        let rows = x.dim(0)
        return rows == 1 ? matvec(x, packed, type: type) : smallM(x, packed, type: type)
    }
}
