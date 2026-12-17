import BasaltCore
import Foundation
import MLX
import MLXNN

public struct UzuMXUTiledGeometry: Sendable, Equatable {
    public let outFeatures: Int
    public let inFeatures: Int
    public let bits: Int
    public let groupSize: Int

    public init(outFeatures: Int, inFeatures: Int, bits: Int, groupSize: Int) {
        self.outFeatures = outFeatures
        self.inFeatures = inFeatures
        self.bits = bits
        self.groupSize = groupSize
    }
}

public struct UzuMXUTiledWeights {
    public let packedWeight: MLXArray
    public let scales: MLXArray
    public let biases: MLXArray
    public let geometry: UzuMXUTiledGeometry

    public var outFeatures: Int { geometry.outFeatures }
    public var inFeatures: Int { geometry.inFeatures }
    public var bits: Int { geometry.bits }
    public var groupSize: Int { geometry.groupSize }

    public init(
        packedWeight: MLXArray,
        scales: MLXArray,
        biases: MLXArray,
        geometry: UzuMXUTiledGeometry
    ) {
        self.packedWeight = packedWeight
        self.scales = scales
        self.biases = biases
        self.geometry = geometry
    }
}

public enum UzuMXUTiledLayout {
    public static let blockRows = 32
    public static let chunkValues = 32
    public static let supportedBits: Set<Int> = [4, 8]
    public static let supportedGroupSizes: Set<Int> = [32, 64, 128]

    private static let packKernel = MLXFast.metalKernel(
        name: "basalt_uzu_mxu_pack_b",
        inputNames: ["weights_in", "dims"],
        outputNames: ["packed_out"],
        source: UzuMXUTiledGemvMSL.packSource,
        header: UzuMXUTiledGemvMSL.header,
        ensureRowContiguous: true
    )

    public static func canPack(weights: AffineQuantizedWeights, inFeatures: Int) -> Bool {
        guard weights.mode == .affine,
              weights.globalScale == nil,
              weights.weight.dtype == .uint32,
              supportedBits.contains(weights.bits),
              supportedGroupSizes.contains(weights.groupSize),
              weights.biases != nil
        else { return false }
        let outFeatures = weights.scales.dim(0)
        return outFeatures > 0
            && outFeatures.isMultiple(of: blockRows)
            && inFeatures > 0
            && inFeatures.isMultiple(of: weights.groupSize)
            && weights.weight.shape == [outFeatures, (inFeatures * weights.bits) / 32]
    }

    public static func pack(
        weights: AffineQuantizedWeights,
        inFeatures: Int,
        useMetal: Bool = true
    ) throws(BasaltError) -> UzuMXUTiledWeights {
        guard canPack(weights: weights, inFeatures: inFeatures), let biases = weights.biases else {
            throw .inferenceError("UzuMXUTiledLayout unsupported weight geometry for inFeatures=\(inFeatures)")
        }
        let outFeatures = weights.scales.dim(0)
        let kChunks = inFeatures / chunkValues
        let nBlocks = outFeatures / blockRows
        let wordsPerChunk = weights.bits == 4 ? 4 : 8
        let packed: MLXArray
        if useMetal, Device.defaultDevice() == .gpu {
            let dims = MLXArray([UInt32(kChunks), UInt32(nBlocks), 0, 0, 0, 0, 0, 0])
            packed = packKernel(
                [contiguous(weights.weight), dims],
                template: [("B", weights.bits)],
                grid: (32 * kChunks, nBlocks, 1),
                threadGroup: (32, 1, 1),
                outputShapes: [[nBlocks, kChunks, blockRows, wordsPerChunk]],
                outputDTypes: [.uint32]
            )[0]
        } else {
            packed = contiguous(
                weights.weight
                    .reshaped(nBlocks, blockRows, kChunks, wordsPerChunk)
                    .transposed(0, 2, 1, 3)
            )
        }
        return UzuMXUTiledWeights(
            packedWeight: packed,
            scales: weights.scales,
            biases: biases,
            geometry: UzuMXUTiledGeometry(
                outFeatures: outFeatures,
                inFeatures: inFeatures,
                bits: weights.bits,
                groupSize: weights.groupSize
            )
        )
    }

    public static func unpackToRowMajor(_ tiled: UzuMXUTiledWeights) -> MLXArray {
        let nBlocks = tiled.outFeatures / blockRows
        let kChunks = tiled.inFeatures / chunkValues
        let wordsPerChunk = tiled.bits == 4 ? 4 : 8
        return contiguous(
            tiled.packedWeight
                .reshaped(nBlocks, kChunks, blockRows, wordsPerChunk)
                .transposed(0, 2, 1, 3)
                .reshaped(tiled.outFeatures, kChunks * wordsPerChunk)
        )
    }
}

public enum UzuMXUTiledGemvKernel {
    public static let maxBatchRows = 4
    public static let supportedDTypes: Set<DType> = [.bfloat16, .float16, .float32]

    private static let gemvKernel = MLXFast.metalKernel(
        name: "basalt_uzu_gemv_mxu_tiled",
        inputNames: ["b", "scales", "biases", "a", "output_bias", "rht_factors", "scalars", "dims"],
        outputNames: ["d"],
        source: UzuMXUTiledGemvMSL.gemvSource,
        header: UzuMXUTiledGemvMSL.header,
        ensureRowContiguous: true
    )

    public static func gemv(
        _ x: MLXArray,
        weights: UzuMXUTiledWeights,
        epilogue: UzuSplitKGemmEpilogue = UzuSplitKGemmEpilogue(),
        useMetal: Bool = true
    ) -> MLXArray {
        let k = x.ndim > 0 ? x.dim(-1) : 0
        let rows = k > 0 ? x.size / k : 0
        let outShape = (x.ndim > 0 ? Array(x.shape.dropLast()) : []) + [weights.outFeatures]
        guard rows > 0, k == weights.inFeatures else {
            return MLXArray.zeros(outShape, dtype: x.dtype)
        }
        guard useMetal,
              Device.defaultDevice() == .gpu,
              rows <= maxBatchRows,
              supportedDTypes.contains(x.dtype),
              weights.outFeatures.isMultiple(of: UzuMXUTiledLayout.blockRows),
              weights.inFeatures.isMultiple(of: UzuMXUTiledLayout.chunkValues)
        else {
            let unpacked = UzuMXUTiledLayout.unpackToRowMajor(weights)
            let affine = AffineQuantizedWeights(
                weight: unpacked,
                scales: weights.scales,
                biases: weights.biases,
                groupSize: weights.groupSize,
                bits: weights.bits
            )
            return UzuSplitKGemmKernel.referenceMatmul(x, weights: affine, epilogue: epilogue)
        }
        return dispatchMetal(x, rows: rows, weights: weights, epilogue: epilogue).reshaped(outShape)
    }

    private static func dispatchMetal(
        _ x: MLXArray,
        rows: Int,
        weights: UzuMXUTiledWeights,
        epilogue: UzuSplitKGemmEpilogue
    ) -> MLXArray {
        let nBlocks = weights.outFeatures / UzuMXUTiledLayout.blockRows
        let outDType: DType = x.dtype == weights.scales.dtype ? x.dtype : .float32
        let dims = MLXArray([
            UInt32(weights.inFeatures), UInt32(weights.outFeatures), UInt32(rows),
            0, 0, 0, 0, 0,
        ])
        let scalars = MLXArray([epilogue.scale, epilogue.softCap ?? 0, 0, 0, 0, 0, 0, 0])
        return gemvKernel(
            [
                contiguous(weights.packedWeight),
                contiguous(weights.scales),
                contiguous(weights.biases),
                contiguous(x.reshaped(rows, weights.inFeatures)),
                padMin8F32(epilogue.bias),
                padMin8I32(epilogue.rhtFactors),
                scalars,
                dims,
            ],
            template: [
                ("T", outDType),
                ("B", weights.bits),
                ("G", weights.groupSize),
                ("HAS_SCALE", epilogue.scale != 1.0),
                ("HAS_BIAS", epilogue.bias != nil),
                ("HAS_SOFT_CAP", (epilogue.softCap ?? 0) > 0),
                ("HAS_RHT", epilogue.rhtFactors != nil),
            ],
            grid: (32, 8 * nBlocks, 1),
            threadGroup: (32, 8, 1),
            outputShapes: [[rows, weights.outFeatures]],
            outputDTypes: [outDType]
        )[0]
    }

    private static func padMin8F32(_ array: MLXArray?) -> MLXArray {
        guard let array else { return MLXArray.zeros([8], type: Float.self) }
        let flat = contiguous(array.dtype == .float32 ? array : array.asType(.float32)).reshaped(-1)
        guard flat.size < 8 else { return flat }
        let pad = MLXArray.zeros([8 - flat.size], type: Float.self)
        return flat.size == 0 ? pad : concatenated([flat, pad], axis: 0)
    }

    private static func padMin8I32(_ array: MLXArray?) -> MLXArray {
        guard let array else { return MLXArray.zeros([8], type: Int32.self) }
        let flat = contiguous(array.dtype == .int32 ? array : array.asType(.int32)).reshaped(-1)
        guard flat.size < 8 else { return flat }
        let pad = MLXArray.zeros([8 - flat.size], type: Int32.self)
        return flat.size == 0 ? pad : concatenated([flat, pad], axis: 0)
    }
}
