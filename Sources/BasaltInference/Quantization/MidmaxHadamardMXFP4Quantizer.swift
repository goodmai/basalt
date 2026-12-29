import BasaltCore
import Foundation
import MLX

package struct MidmaxHadamardWeightMeta: Sendable, Equatable {
    package let originalShape: [Int]
    package let originalDType: DType
    package let config: MidmaxHadamardQuantConfig
    package let metrics: MidmaxQuantMetrics

    package init(
        originalShape: [Int],
        originalDType: DType,
        config: MidmaxHadamardQuantConfig,
        metrics: MidmaxQuantMetrics
    ) {
        self.originalShape = originalShape
        self.originalDType = originalDType
        self.config = config
        self.metrics = metrics
    }
}

package struct MidmaxHadamardQuantizedWeight {
    package let packedCodes: MLXArray
    package let scalesE8M0: MLXArray
    package let signs: MLXArray?
    package let bias: MLXArray?
    package let meta: MidmaxHadamardWeightMeta

    package var globalScale: Float { meta.config.globalScale }
    package var originalShape: [Int] { meta.originalShape }
    package var originalDType: DType { meta.originalDType }
    package var config: MidmaxHadamardQuantConfig { meta.config }
    package var rotatedBlockMSE: Double { meta.metrics.selectedMSE }
    package var standardAbsmaxRotatedMSE: Double { meta.metrics.standardAbsmaxMSE }
    package var midmaxSelectedBlocks: Int { meta.metrics.midmaxSelectedBlocks }
    package var totalBlocks: Int { meta.metrics.totalBlocks }

    package init(
        packedCodes: MLXArray,
        scalesE8M0: MLXArray,
        signs: MLXArray?,
        bias: MLXArray?,
        meta: MidmaxHadamardWeightMeta
    ) {
        self.packedCodes = packedCodes
        self.scalesE8M0 = scalesE8M0
        self.signs = signs
        self.bias = bias
        self.meta = meta
    }
}

package enum MidmaxHadamardMXFP4Quantizer {
    package static func blockHadamardForward(
        _ x: MLXArray,
        signs: MLXArray? = nil,
        blockSize: Int
    ) throws(BasaltError) -> MLXArray {
        try validateTransformInput(x, blockSize: blockSize)
        let xFP32 = toFloat32(x)
        let resolvedSigns = try resolveSigns(signs, width: x.dim(-1))
        return FusedKroneckerRHT.blockHadamardForward(xFP32, signs: resolvedSigns, blockSize: blockSize)
    }

    package static func blockHadamardInverse(
        _ y: MLXArray,
        signs: MLXArray? = nil,
        blockSize: Int
    ) throws(BasaltError) -> MLXArray {
        try validateTransformInput(y, blockSize: blockSize)
        let yFP32 = toFloat32(y)
        let resolvedSigns = try resolveSigns(signs, width: y.dim(-1))
        return FusedKroneckerRHT.blockHadamardInverse(yFP32, signs: resolvedSigns, blockSize: blockSize)
    }

    package static func orthonormalHadamardMatrix(
        blockSize: Int,
        signs: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        try validateBlockSize(blockSize)
        let identity = MLXArray.eye(blockSize, dtype: .float32)
        return try blockHadamardForward(identity, signs: signs, blockSize: blockSize)
    }

    package static func quantize(
        _ weight: MLXArray,
        bias: MLXArray? = nil,
        config: MidmaxHadamardQuantConfig? = nil
    ) throws(BasaltError) -> MidmaxHadamardQuantizedWeight {
        let resolvedConfig: MidmaxHadamardQuantConfig
        if let config {
            resolvedConfig = config
        } else {
            resolvedConfig = try MidmaxHadamardQuantConfig.mxfp4()
        }
        try validateWeight(weight, config: resolvedConfig)
        let leading = Array(weight.shape.dropLast())
        let cols = weight.dim(-1)
        let flatRows = leading.reduce(1, *)
        let detachedBias = try validateAndDetachBias(bias, leadingShape: leading)
        let weightFP32 = toFloat32(weight)
        let signsArray: MLXArray?
        let rotated: MLXArray
        if resolvedConfig.applyHadamard {
            let builtSigns = buildSigns(width: cols, seed: resolvedConfig.hadamardSeed)
            signsArray = builtSigns
            rotated = try blockHadamardForward(weightFP32, signs: builtSigns, blockSize: resolvedConfig.blockSize)
        } else {
            signsArray = nil
            rotated = weightFP32
        }
        let scaled = resolvedConfig.globalScale == 1.0 ? rotated : (rotated / Float(resolvedConfig.globalScale))
        eval(scaled)
        let quantized = try MidmaxScaleSelector.quantizeMatrix(
            scaled.asArray(Float.self),
            rows: flatRows,
            cols: cols,
            format: resolvedConfig.format,
            useMidmax: resolvedConfig.useMidmax
        )
        let packedArray = MLXArray(quantized.packedCodes, leading + [cols / 2])
        let scalesArray = MLXArray(quantized.scalesE8M0, leading + [cols / resolvedConfig.format.groupSize])
        if let signsArray {
            eval(packedArray, scalesArray, signsArray)
        } else {
            eval(packedArray, scalesArray)
        }
        let meta = MidmaxHadamardWeightMeta(
            originalShape: weight.shape,
            originalDType: weight.dtype,
            config: resolvedConfig,
            metrics: quantized.metrics
        )
        return MidmaxHadamardQuantizedWeight(
            packedCodes: packedArray,
            scalesE8M0: scalesArray,
            signs: signsArray,
            bias: detachedBias,
            meta: meta
        )
    }

    package static func dequantize(
        _ quantized: MidmaxHadamardQuantizedWeight,
        outputDType: DType? = nil
    ) throws(BasaltError) -> MLXArray {
        try validateStorage(quantized)
        let leading = Array(quantized.originalShape.dropLast())
        let cols = quantized.originalShape[quantized.originalShape.count - 1]
        let groupSize = quantized.config.format.groupSize
        let groups = cols / groupSize
        let bytes = quantized.packedCodes.asType(.int32)
        let lo = bytes & Int32(0x0F)
        let hi = (bytes >> Int32(4)) & Int32(0x0F)
        let codes = stacked([lo, hi], axis: -1).reshaped(leading + [cols])
        let e2m1LUT = MLXArray(MidmaxScaleSelector.e2m1Values)
        let e8m0LUT = MLXArray(MidmaxScaleSelector.e8m0LUT)
        let decoded = e2m1LUT.take(codes)
        let blockScales = e8m0LUT.take(quantized.scalesE8M0.asType(.int32)).expandedDimensions(axis: -1)
        var restored = (decoded.reshaped(leading + [groups, groupSize]) * blockScales).reshaped(leading + [cols])
        if quantized.globalScale != 1.0 {
            restored = restored * Float(quantized.globalScale)
        }
        if quantized.config.applyHadamard {
            restored = try blockHadamardInverse(restored, signs: quantized.signs, blockSize: quantized.config.blockSize)
        }
        let targetDType = outputDType ?? quantized.originalDType
        return castOutput(restored, to: targetDType)
    }

    package static func reconstructionMSE(
        original: MLXArray,
        reconstructed: MLXArray
    ) throws(BasaltError) -> Double {
        guard original.shape == reconstructed.shape, original.size > 0 else {
            throw .invalidRequestStructure(
                details: "MSE shape mismatch: original \(original.shape) vs reconstructed \(reconstructed.shape)"
            )
        }
        let a = toFloat32(original)
        let b = toFloat32(reconstructed)
        eval(a, b)
        let lhs = a.asArray(Float.self)
        let rhs = b.asArray(Float.self)
        var sumSq = 0.0
        for index in lhs.indices {
            let x = Double(lhs[index])
            let y = Double(rhs[index])
            guard x.isFinite, y.isFinite else {
                throw .invalidRequestStructure(details: "Non-finite value encountered during MSE calculation")
            }
            let diff = x - y
            sumSq += diff * diff
        }
        return sumSq / Double(lhs.count)
    }
}

private extension MidmaxHadamardMXFP4Quantizer {
    static func validateBlockSize(_ blockSize: Int) throws(BasaltError) {
        guard blockSize == 16 || blockSize == 32 else {
            throw .invalidRequestStructure(details: "Block Walsh-Hadamard blockSize must be 16 or 32, got \(blockSize)")
        }
    }

    static func validateTransformInput(_ x: MLXArray, blockSize: Int) throws(BasaltError) {
        try validateBlockSize(blockSize)
        guard x.ndim > 0, x.size > 0, x.dtype.isFloatingPoint, !x.dtype.isComplex else {
            throw .invalidRequestStructure(details: "Block Walsh-Hadamard input must be non-empty real floating-point tensor")
        }
        guard x.dim(-1).isMultiple(of: blockSize) else {
            throw .invalidRequestStructure(
                details: "Block Walsh-Hadamard last dimension \(x.dim(-1)) must be divisible by \(blockSize)"
            )
        }
    }

    static func resolveSigns(_ signs: MLXArray?, width: Int) throws(BasaltError) -> MLXArray {
        guard let signs else {
            return MLXArray.ones([width], dtype: .float32)
        }
        guard signs.ndim == 1, signs.dim(0) == width, signs.dtype.isFloatingPoint, !signs.dtype.isComplex else {
            throw .invalidRequestStructure(details: "Hadamard signs must be 1D real floating-point tensor of length \(width)")
        }
        let signsFP32 = toFloat32(signs)
        let valid = (abs(signsFP32) .== Float(1.0)).all()
        eval(valid)
        guard valid.item(Bool.self) else {
            throw .invalidRequestStructure(details: "Hadamard signs must contain only -1 and +1 entries")
        }
        return signsFP32
    }

    static func buildSigns(width: Int, seed: UInt64?) -> MLXArray {
        guard let seed else {
            return MLXArray.ones([width], dtype: .float32)
        }
        return MLXArray(SylvesterPaleyRHTCore.generateSigns(dimension: width, seed: seed), [width])
    }

    static func validateWeight(_ weight: MLXArray, config: MidmaxHadamardQuantConfig) throws(BasaltError) {
        guard weight.ndim == 2 || weight.ndim == 3 else {
            throw .invalidRequestStructure(details: "Midmax quantizer requires 2D or 3D weight tensor, got \(weight.ndim)D")
        }
        guard weight.shape.allSatisfy({ $0 > 0 }), weight.dtype.isFloatingPoint, !weight.dtype.isComplex else {
            throw .invalidRequestStructure(details: "Midmax quantizer requires non-empty real floating-point weights")
        }
        let cols = weight.dim(-1)
        guard cols.isMultiple(of: config.format.groupSize) else {
            throw .invalidRequestStructure(
                details: "Weight columns \(cols) must be divisible by \(config.format.rawValue) groupSize \(config.format.groupSize)"
            )
        }
        if config.applyHadamard {
            guard cols.isMultiple(of: config.blockSize) else {
                throw .invalidRequestStructure(
                    details: "Weight columns \(cols) must be divisible by Hadamard blockSize \(config.blockSize)"
                )
            }
        }
    }

    static func validateAndDetachBias(_ bias: MLXArray?, leadingShape: [Int]) throws(BasaltError) -> MLXArray? {
        guard let bias else { return nil }
        guard bias.shape == leadingShape, bias.dtype.isFloatingPoint, !bias.dtype.isComplex else {
            throw .invalidRequestStructure(
                details: "Bias shape \(bias.shape) must match leading weight shape \(leadingShape)"
            )
        }
        return detach(bias)
    }

    static func validateStorage(_ quantized: MidmaxHadamardQuantizedWeight) throws(BasaltError) {
        let shape = quantized.originalShape
        guard shape.count == 2 || shape.count == 3, shape.allSatisfy({ $0 > 0 }) else {
            throw .weightsCorrupted(path: "midmax", reason: "Invalid originalShape \(shape)")
        }
        let cols = shape[shape.count - 1]
        let leading = Array(shape.dropLast())
        let groupSize = quantized.config.format.groupSize
        guard cols.isMultiple(of: groupSize),
              quantized.packedCodes.dtype == .uint8,
              quantized.scalesE8M0.dtype == .uint8,
              quantized.packedCodes.shape == leading + [cols / 2],
              quantized.scalesE8M0.shape == leading + [cols / groupSize]
        else {
            throw .weightsCorrupted(path: "midmax", reason: "Quantized payload shape or dtype mismatch")
        }
        guard quantized.globalScale.isFinite, quantized.globalScale > 0 else {
            throw .weightsCorrupted(path: "midmax", reason: "Invalid globalScale \(quantized.globalScale)")
        }
        let finiteScales = (quantized.scalesE8M0.asType(.int32) .< Int32(255)).all()
        eval(finiteScales)
        guard finiteScales.item(Bool.self) else {
            throw .weightsCorrupted(path: "midmax", reason: "E8M0 scales contain NaN byte 0xFF")
        }
        if quantized.config.applyHadamard {
            try validateBlockSize(quantized.config.blockSize)
            guard cols.isMultiple(of: quantized.config.blockSize) else {
                throw .weightsCorrupted(path: "midmax", reason: "Columns \(cols) not divisible by blockSize")
            }
            if let signs = quantized.signs {
                _ = try resolveSigns(signs, width: cols)
            }
        }
    }

    static func toFloat32(_ array: MLXArray) -> MLXArray {
        if array.dtype == .float32 { return array }
        return array.asType(.float32, stream: array.dtype == .float64 ? .cpu : .default)
    }

    static func castOutput(_ array: MLXArray, to dtype: DType) -> MLXArray {
        if array.dtype == dtype { return array }
        return array.asType(dtype, stream: dtype == .float64 ? .cpu : .default)
    }

    static func detach(_ array: MLXArray) -> MLXArray {
        let stopped = stopGradient(array)
        if array.dtype == .float64 {
            return Device.withDefaultDevice(.cpu) {
                stopped + MLXArray(Float(0)).asType(.float64, stream: .cpu)
            }
        }
        return stopped + MLXArray(0, dtype: array.dtype)
    }
}
