import Foundation
import MLX

public enum UzuLayoutPrepareKernel {
    public static let interleavedStripRows = 32
    public static let interleavedLaneRows = 8
    public static let interleavedRowsPerLane = 4
    public static let supportedBLayoutBits: Set<Int> = [2, 4, 8]

    private static let prepareInterleavedKernel = MLXFast.metalKernel(
        name: "uzu_prepare_interleaved_rows",
        inputNames: ["weights", "dims"],
        outputNames: ["packed"],
        source: UzuLayoutPrepareMSL.prepareInterleavedRowsSource,
        header: UzuLayoutPrepareMSL.header,
        ensureRowContiguous: true
    )

    private static let unpackInterleavedKernel = MLXFast.metalKernel(
        name: "uzu_unpack_interleaved_rows",
        inputNames: ["packed", "dims"],
        outputNames: ["unpacked"],
        source: UzuLayoutPrepareMSL.unpackInterleavedRowsSource,
        header: UzuLayoutPrepareMSL.header,
        ensureRowContiguous: true
    )

    private static let prepareBLayoutKernel = MLXFast.metalKernel(
        name: "uzu_gemm_prepare_b_layout",
        inputNames: ["weights", "dims"],
        outputNames: ["packed"],
        source: UzuLayoutPrepareMSL.prepareGemmBLayoutSource,
        header: UzuLayoutPrepareMSL.header,
        ensureRowContiguous: true
    )

    public static func mxuTiledBlockRows(bits: Int) -> Int {
        bits == 2 ? 16 : 32
    }

    public static func requiredRowWordAlignment(bits: Int) -> Int {
        bits == 4 ? 4 : 8
    }

    public static func interleavedWordIndex(row: Int, word: Int, rowWords: Int) -> Int {
        let strip = (row / interleavedStripRows) * interleavedStripRows * rowWords
        let lane = (row % interleavedLaneRows) * interleavedRowsPerLane
        let laneSlot = (row / interleavedLaneRows) % interleavedRowsPerLane
        return strip + word * interleavedStripRows + lane + laneSlot
    }

    public static func supportsInterleavedRows(_ weights: MLXArray) -> Bool {
        guard Device.defaultDevice() == .gpu,
              weights.ndim == 2,
              weights.dtype == .uint32,
              weights.dim(0) > 0,
              weights.dim(1) > 0,
              weights.dim(0).isMultiple(of: interleavedStripRows)
        else { return false }
        return true
    }

    public static func supportsGemmBLayout(_ weights: MLXArray, bits: Int) -> Bool {
        guard Device.defaultDevice() == .gpu,
              supportedBLayoutBits.contains(bits),
              weights.ndim == 2,
              weights.dtype == .uint32,
              weights.dim(0) > 0,
              weights.dim(1) > 0
        else { return false }
        let blockRows = mxuTiledBlockRows(bits: bits)
        let wordAlign = requiredRowWordAlignment(bits: bits)
        return weights.dim(0).isMultiple(of: blockRows) && weights.dim(1).isMultiple(of: wordAlign)
    }

    public static func prepareInterleavedRows(_ weights: MLXArray, useMetal: Bool = true) -> MLXArray {
        guard weights.ndim == 2, weights.dim(0) > 0, weights.dim(1) > 0,
              weights.dim(0).isMultiple(of: interleavedStripRows)
        else { return weights }
        guard useMetal, supportsInterleavedRows(weights) else {
            return referencePrepareInterleavedRows(weights)
        }
        let stripCount = weights.dim(0) / interleavedStripRows
        let rowWords = weights.dim(1)
        let dims = MLXArray([UInt32(rowWords), UInt32(stripCount), 0, 0, 0, 0, 0, 0])
        return prepareInterleavedKernel(
            [weights, dims],
            grid: (1024, stripCount, 1),
            threadGroup: (1024, 1, 1),
            outputShapes: [weights.shape],
            outputDTypes: [.uint32]
        )[0]
    }

    public static func unpackInterleavedRows(_ packed: MLXArray, useMetal: Bool = true) -> MLXArray {
        guard packed.ndim == 2, packed.dim(0) > 0, packed.dim(1) > 0,
              packed.dim(0).isMultiple(of: interleavedStripRows)
        else { return packed }
        guard useMetal, supportsInterleavedRows(packed) else {
            return referenceUnpackInterleavedRows(packed)
        }
        let stripCount = packed.dim(0) / interleavedStripRows
        let rowWords = packed.dim(1)
        let dims = MLXArray([UInt32(rowWords), UInt32(stripCount), 0, 0, 0, 0, 0, 0])
        return unpackInterleavedKernel(
            [packed, dims],
            grid: (1024, stripCount, 1),
            threadGroup: (1024, 1, 1),
            outputShapes: [packed.shape],
            outputDTypes: [.uint32]
        )[0]
    }

    public static func prepareGemmBLayout(
        _ weights: MLXArray,
        bits: Int,
        useMetal: Bool = true
    ) -> MLXArray {
        guard supportedBLayoutBits.contains(bits),
              weights.ndim == 2,
              weights.dim(0) > 0,
              weights.dim(1) > 0,
              weights.dim(0).isMultiple(of: mxuTiledBlockRows(bits: bits)),
              weights.dim(1).isMultiple(of: requiredRowWordAlignment(bits: bits))
        else { return weights }
        guard useMetal, supportsGemmBLayout(weights, bits: bits) else {
            return referencePrepareGemmBLayout(weights, bits: bits)
        }
        let blockRows = mxuTiledBlockRows(bits: bits)
        let rowBlockCount = weights.dim(0) / blockRows
        let rowWords = weights.dim(1)
        let dims = MLXArray([UInt32(rowWords), UInt32(rowBlockCount), 0, 0, 0, 0, 0, 0])
        return prepareBLayoutKernel(
            [weights, dims],
            template: [("BITS", bits)],
            grid: (1024, rowBlockCount, 1),
            threadGroup: (1024, 1, 1),
            outputShapes: [weights.shape],
            outputDTypes: [.uint32]
        )[0]
    }
}

extension UzuLayoutPrepareKernel {
    public static func referencePrepareInterleavedRows(_ weights: MLXArray) -> MLXArray {
        let rows = weights.dim(0)
        let rowWords = weights.dim(1)
        let stripCount = rows / interleavedStripRows
        let clean = contiguous(weights.asType(.uint32))
        eval(clean)
        let src = clean.asArray(UInt32.self)
        var dst = [UInt32](repeating: 0, count: src.count)
        let stripWords = interleavedStripRows * rowWords
        for strip in 0 ..< stripCount {
            let base = strip * stripWords
            for idx in 0 ..< stripWords {
                let slot = idx & 31
                let rm = ((slot & 3) * 8 + (slot >> 2)) * rowWords + (idx >> 5)
                dst[base + idx] = src[base + rm]
            }
        }
        return MLXArray(dst, weights.shape)
    }

    public static func referenceUnpackInterleavedRows(_ packed: MLXArray) -> MLXArray {
        let rows = packed.dim(0)
        let rowWords = packed.dim(1)
        let stripCount = rows / interleavedStripRows
        let clean = contiguous(packed.asType(.uint32))
        eval(clean)
        let src = clean.asArray(UInt32.self)
        var dst = [UInt32](repeating: 0, count: src.count)
        let stripWords = interleavedStripRows * rowWords
        for strip in 0 ..< stripCount {
            let base = strip * stripWords
            for idx in 0 ..< stripWords {
                let slot = idx & 31
                let rm = ((slot & 3) * 8 + (slot >> 2)) * rowWords + (idx >> 5)
                dst[base + rm] = src[base + idx]
            }
        }
        return MLXArray(dst, packed.shape)
    }

    private static func codesInActivationOrderW2(_ src: [UInt32], baseIdx: Int, column: Int) -> UInt32 {
        let sourceByte = column / 4
        var packed: UInt32 = 0
        for sw in 0 ..< 4 {
            let codes = src[baseIdx + sw] >> (8 * sourceByte)
            for code in 0 ..< 4 {
                packed |= ((codes >> (2 * code)) & 3) << (8 * code + 2 * sw)
            }
        }
        return packed
    }

    public static func referencePrepareGemmBLayout(_ weights: MLXArray, bits: Int) -> MLXArray {
        let blockRows = mxuTiledBlockRows(bits: bits)
        let rowBlockCount = weights.dim(0) / blockRows
        let rowWords = weights.dim(1)
        let colFrags = bits == 4 ? 1 : 2
        let laneWords = (blockRows / 16) * 2 * colFrags
        let rowSlotStride = bits == 2 ? 1 : colFrags
        let colStride = bits == 2 ? 2 : 1
        let blockWords = blockRows * rowWords
        let clean = contiguous(weights.asType(.uint32))
        eval(clean)
        let src = clean.asArray(UInt32.self)
        var dst = [UInt32](repeating: 0, count: src.count)
        for rb in 0 ..< rowBlockCount {
            let blockOff = rb * blockWords
            for idx in 0 ..< blockWords {
                let chunk = idx / (32 * laneWords)
                let word = idx % laneWords
                let lane = (idx / laneWords) & 31
                let quad = lane >> 2
                let posY = (quad & 4) + ((lane >> 1) & 3)
                let posX = ((quad & 2) + (lane & 1)) * 4
                let fragRow = word / (2 * colFrags)
                let rowSlot = (word / rowSlotStride) & 1
                let fragCol = (word / colStride) % colFrags
                let row = posY + fragRow * 16 + rowSlot * 8
                let srcOff = blockOff + row * rowWords + (chunk * colFrags + fragCol) * 4
                dst[blockOff + idx] = bits == 2
                    ? codesInActivationOrderW2(src, baseIdx: srcOff, column: posX)
                    : src[srcOff + (posX >> 2)]
            }
        }
        return MLXArray(dst, weights.shape)
    }
}
