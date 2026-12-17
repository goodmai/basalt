import Foundation
import MLX

public struct UzuTrellisFormat: Sendable, Equatable {
    public static let kStep = 64
    public static let weightBias = 54
    public static let stateBits = 16
    public static let laneColumns = 16
    public static let rowAlignment = 16

    public let vectorWidth: Int
    public let transitionBits: Int
    public let restartColumns: Int

    public init(vectorWidth: Int, transitionBits: Int, restartColumns: Int = 0) {
        self.vectorWidth = vectorWidth
        self.transitionBits = transitionBits
        self.restartColumns = restartColumns
    }

    public func blockBits(blockColumns: Int) -> Int {
        let stateCount = blockColumns / max(1, vectorWidth)
        return Self.stateBits + (stateCount - 1) * transitionBits
    }

    public func rowBytes(k: Int) -> Int {
        if restartColumns == 0 {
            return (blockBits(blockColumns: k) + 7) / 8
        }
        let streamBits = (k / restartColumns) * blockBits(blockColumns: restartColumns)
        let streamBytes = (streamBits + 7) / 8
        return ((streamBytes + Self.rowAlignment - 1) / Self.rowAlignment) * Self.rowAlignment
    }

    public var isValid: Bool {
        guard vectorWidth == 2 || vectorWidth == 4,
              (2 ... 10).contains(transitionBits),
              restartColumns == 0 || (restartColumns >= Self.laneColumns && restartColumns.isMultiple(of: Self.laneColumns))
        else { return false }
        if restartColumns != 0 {
            let blockStates = restartColumns / vectorWidth
            return (blockStates & (blockStates - 1)) == 0
        }
        return true
    }
}

public struct UzuTrellisGemmCodebook: Sendable, Equatable {
    public let scale: Float
    public let offsets: SIMD4<Float>

    public init(scale: Float = 1.0, offsets: SIMD4<Float> = .zero) {
        self.scale = scale
        self.offsets = offsets
    }

    func toMLXArray() -> MLXArray {
        MLXArray([scale, offsets.x, offsets.y, offsets.z, offsets.w, 0, 0, 0])
    }
}

public struct UzuTrellisSpec: Sendable, Equatable {
    public let format: UzuTrellisFormat
    public let codebook: UzuTrellisGemmCodebook

    public init(format: UzuTrellisFormat, codebook: UzuTrellisGemmCodebook = .init()) {
        self.format = format
        self.codebook = codebook
    }
}

public struct UzuTrellisGemmInputs {
    public let activations: MLXArray
    public let columnGroupSums: MLXArray
    public let activationScales: MLXArray
    public let codes: MLXArray
    public let rowScales: MLXArray
    public let spec: UzuTrellisSpec

    public var codebook: UzuTrellisGemmCodebook { spec.codebook }
    public var format: UzuTrellisFormat { spec.format }

    public init(
        activations: MLXArray,
        columnGroupSums: MLXArray,
        activationScales: MLXArray,
        codes: MLXArray,
        rowScales: MLXArray,
        spec: UzuTrellisSpec
    ) {
        self.activations = activations
        self.columnGroupSums = columnGroupSums
        self.activationScales = activationScales
        self.codes = codes
        self.rowScales = rowScales
        self.spec = spec
    }

    public init(
        transform: UzuTrellisTransformOutput,
        codes: MLXArray,
        rowScales: MLXArray,
        spec: UzuTrellisSpec
    ) {
        self.activations = transform.activations
        self.columnGroupSums = transform.columnGroupSums
        self.activationScales = transform.scales
        self.codes = codes
        self.rowScales = rowScales
        self.spec = spec
    }
}

public enum UzuTrellisGemmKernels {
    public static let supportedOutputDTypes: Set<DType> = [.bfloat16, .float16, .float32]
    public static let maxDecodeBatch = 8

    private static let decodeKernel = MLXFast.metalKernel(
        name: "uzu_gemm_trellis_decode",
        inputNames: [
            "activations", "column_group_sums", "activation_scales",
            "codes", "row_scales", "codebook", "dims",
        ],
        outputNames: ["output"],
        source: UzuTrellisGemmMSL.decodeSource,
        header: UzuTrellisGemmMSL.header,
        ensureRowContiguous: true
    )

    private static let gatherKernel = MLXFast.metalKernel(
        name: "uzu_gemm_trellis_gather",
        inputNames: [
            "activations", "column_group_sums", "activation_scales",
            "codes", "row_scales", "codebook", "gather_indices", "dims",
        ],
        outputNames: ["output"],
        source: UzuTrellisGemmMSL.gatherSource,
        header: UzuTrellisGemmMSL.header,
        ensureRowContiguous: true
    )

    private static let prefillKernel = MLXFast.metalKernel(
        name: "uzu_gemm_trellis_prefill",
        inputNames: [
            "activations", "column_group_sums", "activation_scales",
            "codes", "row_scales", "codebook", "dims",
        ],
        outputNames: ["output", "partial_sums"],
        source: UzuTrellisGemmMSL.prefillGemmSource,
        header: UzuTrellisGemmMSL.header,
        ensureRowContiguous: true
    )

    private static let reduceKernel = MLXFast.metalKernel(
        name: "uzu_gemm_trellis_reduce",
        inputNames: [
            "partial_sums", "column_group_sums", "activation_scales",
            "row_scales", "codebook", "dims",
        ],
        outputNames: ["output"],
        source: UzuTrellisGemmMSL.reduceSource,
        header: UzuTrellisGemmMSL.header,
        ensureRowContiguous: true
    )

    public static func supports(
        _ inputs: UzuTrellisGemmInputs,
        outputDType: DType = .bfloat16
    ) -> Bool {
        guard Device.defaultDevice() == .gpu,
              supportedOutputDTypes.contains(outputDType),
              inputs.format.isValid,
              inputs.activations.ndim == 2,
              inputs.codes.ndim == 2,
              inputs.activations.dtype == .int8,
              inputs.codes.dtype == .uint8
        else { return false }
        let m = inputs.activations.dim(0)
        let k = inputs.activations.dim(1)
        let n = inputs.codes.dim(0)
        let rbytes = inputs.format.rowBytes(k: k)
        guard m >= 1, n >= 1, k >= 16, k.isMultiple(of: 16),
              inputs.format.restartColumns == 0 || k.isMultiple(of: inputs.format.restartColumns),
              inputs.codes.dim(1) == rbytes,
              inputs.columnGroupSums.size == m * 4,
              inputs.activationScales.size == m,
              inputs.rowScales.size == n
        else { return false }
        return true
    }
}

extension UzuTrellisGemmKernels {
    public static func decode(
        _ inputs: UzuTrellisGemmInputs,
        outputDType: DType = .bfloat16,
        useMetal: Bool = true
    ) -> MLXArray {
        let m = inputs.activations.dim(0)
        let n = inputs.codes.dim(0)
        let k = inputs.activations.dim(1)
        guard useMetal,
              m >= 1,
              m <= maxDecodeBatch,
              supports(inputs, outputDType: outputDType)
        else {
            return referenceMatmul(inputs, outputDType: outputDType)
        }
        let dims = MLXArray([
            UInt32(k), UInt32(n), UInt32(n), UInt32(inputs.codes.size),
            0, 0, 0, 0,
        ])
        let rowBlocks = (n + 31) / 32
        return decodeKernel(
            [
                inputs.activations.asType(.int8).reshaped(m, k),
                inputs.columnGroupSums.asType(.float32).reshaped(m, 4),
                inputs.activationScales.asType(.float32).reshaped(m),
                inputs.codes.asType(.uint8).reshaped(-1),
                inputs.rowScales.asType(.float32).reshaped(n),
                inputs.codebook.toMLXArray(),
                dims,
            ],
            template: [
                ("T", outputDType),
                ("BATCH", m),
                ("VW", inputs.format.vectorWidth),
                ("TB", inputs.format.transitionBits),
                ("RC", inputs.format.restartColumns),
            ],
            grid: (rowBlocks * 32, 8, 1),
            threadGroup: (32, 8, 1),
            outputShapes: [[m, n]],
            outputDTypes: [outputDType]
        )[0]
    }

    public static func gather(
        _ inputs: UzuTrellisGemmInputs,
        indices: MLXArray,
        firstRow: Int = 0,
        rowCount: Int? = nil,
        outputDType: DType = .bfloat16,
        useMetal: Bool = true
    ) -> MLXArray {
        let m = inputs.activations.dim(0)
        let k = inputs.activations.dim(1)
        let n = indices.ndim == 2 ? indices.dim(1) : 0
        let gCount = rowCount ?? inputs.codes.dim(0)
        guard useMetal,
              m >= 1,
              n >= 1,
              indices.shape == [m, n],
              supports(inputs, outputDType: outputDType),
              gCount <= inputs.codes.dim(0)
        else {
            return referenceGather(
                inputs, indices: indices, firstRow: firstRow, rowCount: gCount, outputDType: outputDType
            )
        }
        let dims = MLXArray([
            UInt32(m), UInt32(n), UInt32(k), UInt32(n),
            UInt32(max(0, firstRow)), UInt32(max(0, gCount)), UInt32(inputs.codes.size), 0,
        ])
        let elemBlocks = (m * n + 31) / 32
        return gatherKernel(
            [
                inputs.activations.asType(.int8).reshaped(m, k),
                inputs.columnGroupSums.asType(.float32).reshaped(m, 4),
                inputs.activationScales.asType(.float32).reshaped(m),
                inputs.codes.asType(.uint8).reshaped(-1),
                inputs.rowScales.asType(.float32).reshaped(-1),
                inputs.codebook.toMLXArray(),
                indices.asType(.uint32).reshaped(-1),
                dims,
            ],
            template: [
                ("T", outputDType),
                ("VW", inputs.format.vectorWidth),
                ("TB", inputs.format.transitionBits),
                ("RC", inputs.format.restartColumns),
            ],
            grid: (elemBlocks * 32, 8, 1),
            threadGroup: (32, 8, 1),
            outputShapes: [[m, n]],
            outputDTypes: [outputDType]
        )[0]
    }
}

extension UzuTrellisGemmKernels {
    public static func matmul(
        _ inputs: UzuTrellisGemmInputs,
        partitionCount: Int = 1,
        outputDType: DType = .bfloat16,
        useMetal: Bool = true
    ) -> MLXArray {
        let m = inputs.activations.dim(0)
        let k = inputs.activations.dim(1)
        let n = inputs.codes.dim(0)
        guard useMetal, supports(inputs, outputDType: outputDType) else {
            return referenceMatmul(inputs, outputDType: outputDType)
        }
        let kSteps = (k + 31) / 32
        let parts = max(1, min(partitionCount, kSteps))
        let stepsPerPart = (kSteps + parts - 1) / parts
        let splitK = parts > 1
        let dims = MLXArray([
            UInt32(m), UInt32(n), UInt32(k), UInt32(n),
            UInt32(stepsPerPart), UInt32(inputs.codes.size), 0, 0,
        ])
        let mTiles = (m + 31) / 32
        let nTiles = (n + 31) / 32
        let outShape = splitK ? [1, 1] : [m, n]
        let partShape = splitK ? [parts, m, n] : [1, 1]
        let codebookArr = inputs.codebook.toMLXArray()
        let cgArr = inputs.columnGroupSums.asType(.float32).reshaped(m, 4)
        let actScArr = inputs.activationScales.asType(.float32).reshaped(m)
        let rowScArr = inputs.rowScales.asType(.float32).reshaped(n)
        let raw = prefillKernel(
            [
                inputs.activations.asType(.int8).reshaped(m, k),
                cgArr,
                actScArr,
                inputs.codes.asType(.uint8).reshaped(-1),
                rowScArr,
                codebookArr,
                dims,
            ],
            template: [
                ("T", outputDType),
                ("SPLIT_K", splitK),
                ("VW", inputs.format.vectorWidth),
                ("TB", inputs.format.transitionBits),
                ("RC", inputs.format.restartColumns),
            ],
            grid: (nTiles * 128, mTiles, parts),
            threadGroup: (128, 1, 1),
            outputShapes: [outShape, partShape],
            outputDTypes: [outputDType, .int32]
        )
        if !splitK { return raw[0] }
        return dispatchSplitKReduce(
            partials: raw[1],
            inputs: inputs,
            parts: parts,
            outputDType: outputDType
        )
    }

    private static func dispatchSplitKReduce(
        partials: MLXArray,
        inputs: UzuTrellisGemmInputs,
        parts: Int,
        outputDType: DType
    ) -> MLXArray {
        let m = inputs.activations.dim(0)
        let n = inputs.codes.dim(0)
        let reduceDims = MLXArray([UInt32(m), UInt32(n), UInt32(n), UInt32(parts), 0, 0, 0, 0])
        let reduceGrid = ((m * n + 255) / 256) * 256
        return reduceKernel(
            [
                partials,
                inputs.columnGroupSums.asType(.float32).reshaped(m, 4),
                inputs.activationScales.asType(.float32).reshaped(m),
                inputs.rowScales.asType(.float32).reshaped(n),
                inputs.codebook.toMLXArray(),
                reduceDims,
            ],
            template: [("T", outputDType)],
            grid: (reduceGrid, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[m, n]],
            outputDTypes: [outputDType]
        )[0]
    }
}

extension UzuTrellisGemmKernels {
    private static func hashPre(_ state: UInt32) -> UInt32 {
        var h = state &* 0xCFCCB83F &+ 0x584B4AA3
        h ^= h >> 16
        return h &* 0x85EBCA6B
    }

    private static func biasedWeights(_ hashBytes: UInt32) -> UInt32 {
        let nfs = hashBytes &- 3 &* ((hashBytes >> 2) & 0x33333333)
        let bfs = (nfs &+ (nfs >> 4)) & 0x0F0F0F0F
        let dither = ((hashBytes & 0x0F0F0F0F) &* 3) & 0x0F0F0F0F
        return (bfs << 3) &+ dither
    }

    private static func pairWeights(_ s0: UInt32, _ s1: UInt32) -> UInt32 {
        let h0 = hashPre(s0)
        let h1 = hashPre(s1)
        let lo = (h0 & 0x0000FFFF) | ((h1 & 0x0000FFFF) << 16)
        let hi = (h1 & 0xFFFF0000) | ((h0 >> 16) & 0x0000FFFF)
        return biasedWeights(lo ^ hi)
    }

    private static func decodeWindowQuad(
        format: UzuTrellisFormat,
        bytes: [UInt8],
        rowStartByte: Int,
        codeCol: Int,
        k: Int
    ) -> [UInt32] {
        let tb = format.transitionBits
        let spl = 16 / format.vectorWidth
        let ws = format.restartColumns == 0
            ? spl
            : min(spl, 1 << (format.restartColumns / format.vectorWidth).trailingZeroBitCount)
        let spww = 4 / format.vectorWidth
        let blockCols = format.restartColumns != 0 ? format.restartColumns : k
        let blockSz = format.blockBits(blockColumns: blockCols)
        let bitsWin = 16 + (ws - 1) * tb
        var result = [UInt32](repeating: 0, count: 4)
        for win in 0 ..< (spl / ws) {
            let col = codeCol + win * ws * format.vectorWidth
            let blk = format.restartColumns != 0 ? (col / blockCols) : 0
            let sib = (col % blockCols) / format.vectorWidth
            let firstBit = blk * blockSz + blockSz - 16 - (sib + ws - 1) * tb
            let byteIdx = rowStartByte + (firstBit >> 3)
            let bitOff = firstBit & 7
            let maxBytes = (bitOff + bitsWin + 7) >> 3
            var w = [UInt32](repeating: 0, count: 3)
            for bi in 0 ..< maxBytes {
                let pos = byteIdx + bi
                let bv = pos < bytes.count ? UInt32(bytes[pos]) : 0
                w[bi >> 2] |= bv << ((bi & 3) * 8)
            }
            let w0 = (w[0] >> bitOff) | ((w[1] << 1) << (31 - bitOff))
            let w1 = (w[1] >> bitOff) | ((w[2] << 1) << (31 - bitOff))
            let w2 = w[2] >> bitOff
            for outI in 0 ..< (ws / spww) {
                let fsb = (ws - 1 - outI * spww) * tb
                let s0 = extractState(w0, w1, w2, firstBit: fsb)
                let val: UInt32
                if format.vectorWidth == 4 {
                    let h = hashPre(s0)
                    val = biasedWeights(h ^ (h >> 16))
                } else {
                    let s1 = extractState(w0, w1, w2, firstBit: fsb - tb)
                    val = pairWeights(s0, s1)
                }
                result[win * (ws / spww) + outI] = val
            }
        }
        return result
    }

    private static func extractState(_ w0: UInt32, _ w1: UInt32, _ w2: UInt32, firstBit: Int) -> UInt32 {
        let word = firstBit >> 5
        let bit = firstBit & 31
        let lo = word == 0 ? w0 : (word == 1 ? w1 : w2)
        var val = lo >> bit
        if bit + 16 > 32 {
            val |= (word == 0 ? w1 : w2) << (32 - bit)
        }
        return val & 0xFFFF
    }
}

extension UzuTrellisGemmKernels {
    public static func dequantizeWeights(
        codes: MLXArray,
        rowScales: MLXArray,
        codebook: UzuTrellisGemmCodebook,
        format: UzuTrellisFormat,
        k: Int
    ) -> MLXArray {
        let n = codes.dim(0)
        let rbytes = format.rowBytes(k: k)
        let codesU8 = codes.asType(.uint8).reshaped(n, rbytes)
        let scalesF = rowScales.asType(.float32).reshaped(n)
        eval(codesU8, scalesF)
        let bytes = codesU8.asArray(UInt8.self)
        let scaleHost = scalesF.asArray(Float.self)
        let off = [codebook.offsets.x, codebook.offsets.y, codebook.offsets.z, codebook.offsets.w]
        var weights = [Float](repeating: 0, count: n * k)
        for row in 0 ..< n {
            let rowByte = row * rbytes
            let rs = scaleHost[row]
            for col in stride(from: 0, to: k, by: 16) {
                let quad = decodeWindowQuad(
                    format: format, bytes: bytes, rowStartByte: rowByte, codeCol: col, k: k
                )
                for q in 0 ..< 4 {
                    let word = quad[q]
                    for c in 0 ..< 4 {
                        let kIdx = col + q * 4 + c
                        let level = Float(Int((word >> (8 * c)) & 0xFF) - UzuTrellisFormat.weightBias)
                        weights[row * k + kIdx] = (level * codebook.scale + off[kIdx & 3]) * rs
                    }
                }
            }
        }
        return MLXArray(weights, [n, k])
    }

    public static func referenceMatmul(
        _ inputs: UzuTrellisGemmInputs,
        outputDType: DType = .bfloat16
    ) -> MLXArray {
        let m = inputs.activations.dim(0)
        let k = inputs.activations.dim(1)
        let n = inputs.codes.dim(0)
        let w = dequantizeWeights(
            codes: inputs.codes,
            rowScales: inputs.rowScales,
            codebook: inputs.codebook,
            format: inputs.format,
            k: k
        )
        let x = inputs.activations.asType(.float32).reshaped(m, k)
        let y = MLX.matmul(x, w.T) * inputs.activationScales.asType(.float32).reshaped(m, 1)
        return y.asType(outputDType).reshaped(m, n)
    }

    public static func referenceGather(
        _ inputs: UzuTrellisGemmInputs,
        indices: MLXArray,
        firstRow: Int = 0,
        rowCount: Int? = nil,
        outputDType: DType = .bfloat16
    ) -> MLXArray {
        let m = inputs.activations.dim(0)
        let k = inputs.activations.dim(1)
        let n = indices.dim(1)
        let gCount = rowCount ?? inputs.codes.dim(0)
        let w = dequantizeWeights(
            codes: inputs.codes,
            rowScales: inputs.rowScales,
            codebook: inputs.codebook,
            format: inputs.format,
            k: k
        )
        let idxU32 = indices.asType(.int64) - Int64(firstRow)
        let inWindow = (idxU32 .>= 0) .&& (idxU32 .< Int64(gCount))
        let safeIdx = MLX.where(inWindow, idxU32, MLXArray(Int64(0)))
        let gatheredW = w[safeIdx.reshaped(-1)].reshaped(m, n, k)
        let x = inputs.activations.asType(.float32).reshaped(m, 1, k)
        let raw = sum(gatheredW * x, axis: -1) * inputs.activationScales.asType(.float32).reshaped(m, 1)
        let masked = MLX.where(inWindow, raw, MLXArray(Float(0)))
        return masked.asType(outputDType)
    }
}
