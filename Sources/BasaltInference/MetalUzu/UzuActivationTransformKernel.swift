import Foundation
import MLX

public enum UzuActivationTransformOp: UInt32, Sendable, CaseIterable {
    case inputRht = 0
    case outputRht = 1
    case quantize = 2
    case quantizeWithGroupSums = 3
    case packHalf = 4
}

public struct UzuActivationTransformConfig: Sendable, Equatable {
    public let op: UzuActivationTransformOp
    public let hadamardSize: Int
    public let groupedByWeightNibble: Bool
    public let activationScaleGroupSize: Int
    public let sumGroupSize: Int
    public let weightBits: Int

    public init(
        op: UzuActivationTransformOp = .quantize,
        hadamardSize: Int = 32,
        groupedByWeightNibble: Bool = false,
        activationScaleGroupSize: Int = 32,
        sumGroupSize: Int = 32,
        weightBits: Int = 4
    ) {
        self.op = op
        self.hadamardSize = hadamardSize
        self.groupedByWeightNibble = groupedByWeightNibble
        self.activationScaleGroupSize = activationScaleGroupSize
        self.sumGroupSize = sumGroupSize
        self.weightBits = weightBits
    }
}

public struct UzuActivationQuantizedOutput {
    public let quantized: MLXArray
    public let scales: MLXArray
    public let groupSums: MLXArray?

    public init(quantized: MLXArray, scales: MLXArray, groupSums: MLXArray?) {
        self.quantized = quantized
        self.scales = scales
        self.groupSums = groupSums
    }
}

public struct UzuTrellisTransformOutput {
    public let activations: MLXArray
    public let columnGroupSums: MLXArray
    public let scales: MLXArray

    public init(activations: MLXArray, columnGroupSums: MLXArray, scales: MLXArray) {
        self.activations = activations
        self.columnGroupSums = columnGroupSums
        self.scales = scales
    }
}

public enum UzuActivationTransformKernel {
    public static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]
    public static let supportedHadamardSizes: Set<Int> = [0, 32, 64, 128]
    public static let supportedGroupSizes: Set<Int> = [32, 64, 128]

    private static let fpKernel = MLXFast.metalKernel(
        name: "uzu_activation_transform_fp",
        inputNames: ["input", "rht_factors", "bias", "dims"],
        outputNames: ["fp_out"],
        source: UzuActivationTransformMSL.fpTransformSource,
        header: UzuActivationTransformMSL.header,
        ensureRowContiguous: true
    )

    private static let quantKernel = MLXFast.metalKernel(
        name: "uzu_activation_transform_quant",
        inputNames: ["input", "rht_factors", "dims"],
        outputNames: ["q_out", "scales_out", "group_sums_out"],
        source: UzuActivationTransformMSL.quantizeSource,
        header: UzuActivationTransformMSL.header,
        ensureRowContiguous: true
    )

    private static let packHalfKernel = MLXFast.metalKernel(
        name: "uzu_activation_transform_pack_half",
        inputNames: ["input", "rht_factors", "dims"],
        outputNames: ["packed_half_out"],
        source: UzuActivationTransformMSL.packHalfSource,
        header: UzuActivationTransformMSL.header,
        ensureRowContiguous: true
    )

    private static let trellisKernel = MLXFast.metalKernel(
        name: "uzu_trellis_transform",
        inputNames: ["input", "rht_factors", "mixing", "dims"],
        outputNames: ["activations", "column_group_sums", "scales"],
        source: UzuActivationTransformMSL.trellisTransformSource,
        header: UzuActivationTransformMSL.trellisHeader,
        ensureRowContiguous: true
    )

    public static func supportsFP(
        _ input: MLXArray,
        hadamardSize: Int,
        rhtFactors: MLXArray?,
        bias: MLXArray?
    ) -> Bool {
        guard Device.defaultDevice() == .gpu,
              input.ndim >= 1,
              input.size > 0,
              supportedDTypes.contains(input.dtype),
              supportedHadamardSizes.contains(hadamardSize)
        else { return false }
        let elems = input.dim(-1)
        if hadamardSize != 0 {
            guard elems.isMultiple(of: hadamardSize),
                  let rhtFactors,
                  rhtFactors.size == elems
            else { return false }
        }
        if let bias {
            guard bias.size == elems, supportedDTypes.contains(bias.dtype) else { return false }
        }
        return true
    }

    public static func supportsQuantize(
        _ input: MLXArray,
        rhtFactors: MLXArray?,
        config: UzuActivationTransformConfig
    ) -> Bool {
        guard Device.defaultDevice() == .gpu,
              input.ndim >= 1,
              input.size > 0,
              supportedDTypes.contains(input.dtype),
              supportedHadamardSizes.contains(config.hadamardSize),
              supportedGroupSizes.contains(config.activationScaleGroupSize),
              supportedGroupSizes.contains(config.sumGroupSize)
        else { return false }
        let elems = input.dim(-1)
        guard elems.isMultiple(of: config.activationScaleGroupSize),
              elems.isMultiple(of: config.sumGroupSize),
              elems.isMultiple(of: 4)
        else { return false }
        if config.hadamardSize != 0 {
            guard elems.isMultiple(of: config.hadamardSize),
                  let rhtFactors,
                  rhtFactors.size == elems
            else { return false }
        }
        return true
    }

    public static func supportsPackHalf(
        _ input: MLXArray,
        rhtFactors: MLXArray?,
        config: UzuActivationTransformConfig
    ) -> Bool {
        guard Device.defaultDevice() == .gpu,
              input.ndim >= 1,
              input.size > 0,
              supportedDTypes.contains(input.dtype),
              supportedHadamardSizes.contains(config.hadamardSize),
              [2, 4].contains(config.weightBits)
        else { return false }
        let validBlockK = config.weightBits == 2 ? [128] : [32, 64]
        guard validBlockK.contains(config.sumGroupSize) else { return false }
        let elems = input.dim(-1)
        let batch = elems > 0 ? input.size / elems : 0
        guard batch <= 8, elems.isMultiple(of: config.sumGroupSize) else { return false }
        if config.hadamardSize != 0 {
            guard elems.isMultiple(of: config.hadamardSize),
                  let rhtFactors,
                  rhtFactors.size == elems
            else { return false }
        }
        return true
    }

    public static func supportsTrellis(
        _ input: MLXArray,
        rhtFactors: MLXArray,
        mixing: MLXArray
    ) -> Bool {
        guard Device.defaultDevice() == .gpu,
              input.ndim >= 1,
              input.size > 0,
              supportedDTypes.contains(input.dtype)
        else { return false }
        let dim = input.dim(-1)
        let hadamard = dim & -dim
        let mixingDim = hadamard > 0 ? dim / hadamard : 0
        guard dim <= 20480,
              hadamard >= 512,
              hadamard <= 4096,
              mixingDim >= 1,
              mixingDim <= 40,
              rhtFactors.size == dim,
              mixing.size == mixingDim * mixingDim
        else { return false }
        return true
    }
}

extension UzuActivationTransformKernel {
    public static func transformFP(
        _ input: MLXArray,
        rhtFactors: MLXArray?,
        bias: MLXArray? = nil,
        op: UzuActivationTransformOp = .inputRht,
        hadamardSize: Int = 32,
        useMetal: Bool = true
    ) -> MLXArray {
        let isOutputRht = op == .outputRht
        let elems = input.ndim > 0 ? input.dim(-1) : 0
        let batch = elems > 0 ? input.size / elems : 0
        guard useMetal,
              batch > 0,
              elems > 0,
              op == .inputRht || op == .outputRht,
              supportsFP(input, hadamardSize: hadamardSize, rhtFactors: rhtFactors, bias: bias)
        else {
            return referenceTransformFP(
                input, rhtFactors: rhtFactors, bias: bias, op: op, hadamardSize: hadamardSize
            )
        }
        let factorsArr = (rhtFactors?.asType(.int32).reshaped(-1))
            ?? MLXArray([Int32](repeating: 1, count: 8))
        let biasArr = bias?.asType(input.dtype).reshaped(-1)
            ?? MLXArray.zeros([8], dtype: input.dtype)
        let dims = MLXArray([UInt32(elems), UInt32(batch), 0, 0, 0, 0, 0, 0])
        let tiles = (elems + 511) / 512
        let out = fpKernel(
            [input.reshaped(batch, elems), factorsArr, biasArr, dims],
            template: [
                ("T", input.dtype),
                ("H_SIZE", hadamardSize),
                ("OUTPUT_RHT", isOutputRht),
                ("HAS_BIAS", bias != nil),
                ("IS_BF16", input.dtype == .bfloat16),
            ],
            grid: (tiles * 128, batch, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[batch, elems]],
            outputDTypes: [input.dtype]
        )[0]
        return out.reshaped(input.shape)
    }

    public static func quantize(
        _ input: MLXArray,
        rhtFactors: MLXArray?,
        config: UzuActivationTransformConfig,
        useMetal: Bool = true
    ) -> UzuActivationQuantizedOutput {
        let elems = input.ndim > 0 ? input.dim(-1) : 0
        let batch = elems > 0 ? input.size / elems : 0
        let emitsSums = config.op == .quantizeWithGroupSums
        guard useMetal,
              batch > 0,
              elems > 0,
              config.op == .quantize || emitsSums,
              supportsQuantize(input, rhtFactors: rhtFactors, config: config)
        else {
            return referenceQuantize(input, rhtFactors: rhtFactors, config: config)
        }
        let factorsArr = (rhtFactors?.asType(.int32).reshaped(-1))
            ?? MLXArray([Int32](repeating: 1, count: 8))
        let dims = MLXArray([UInt32(elems), UInt32(batch), 0, 0, 0, 0, 0, 0])
        let tiles = (elems + 511) / 512
        let scaleGroups = elems / config.activationScaleGroupSize
        let sumGroups = emitsSums ? (elems / config.sumGroupSize) : 1
        let sumRows = emitsSums ? batch : 1
        let out = quantKernel(
            [input.reshaped(batch, elems), factorsArr, dims],
            template: [
                ("T", input.dtype),
                ("H_SIZE", config.hadamardSize),
                ("GROUPED_NIBBLE", config.groupedByWeightNibble),
                ("EMIT_SUMS", emitsSums),
                ("SCALE_GS", config.activationScaleGroupSize),
                ("SUM_GS", config.sumGroupSize),
            ],
            grid: (tiles * 128, batch, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[batch, elems], [batch, scaleGroups], [sumRows, sumGroups]],
            outputDTypes: [.int8, .float32, .int32]
        )
        let lead = Array(input.shape.dropLast())
        return UzuActivationQuantizedOutput(
            quantized: out[0].reshaped(input.shape),
            scales: out[1].reshaped(lead + [scaleGroups]),
            groupSums: emitsSums ? out[2].reshaped(lead + [sumGroups]) : nil
        )
    }

    public static func packHalf(
        _ input: MLXArray,
        rhtFactors: MLXArray?,
        config: UzuActivationTransformConfig,
        useMetal: Bool = true
    ) -> MLXArray {
        let elems = input.ndim > 0 ? input.dim(-1) : 0
        let batch = elems > 0 ? input.size / elems : 0
        guard useMetal,
              batch > 0,
              elems > 0,
              supportsPackHalf(input, rhtFactors: rhtFactors, config: config)
        else {
            return referencePackHalf(input, rhtFactors: rhtFactors, config: config)
        }
        let paddedBatch = max(8, ((batch + 7) / 8) * 8)
        let groupWords = 32 * (config.sumGroupSize / 8) + 16
        let totalWords = (elems / config.sumGroupSize) * groupWords
        let factorsArr = (rhtFactors?.asType(.int32).reshaped(-1))
            ?? MLXArray([Int32](repeating: 1, count: 8))
        let dims = MLXArray([UInt32(elems), UInt32(batch), 0, 0, 0, 0, 0, 0])
        let tiles = (elems + 511) / 512
        return packHalfKernel(
            [input.reshaped(batch, elems), factorsArr, dims],
            template: [
                ("T", input.dtype),
                ("H_SIZE", config.hadamardSize),
                ("BLOCK_K", config.sumGroupSize),
                ("W_BITS", config.weightBits),
            ],
            grid: (tiles * 128, paddedBatch, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[totalWords]],
            outputDTypes: [.uint32]
        )[0]
    }
}

extension UzuActivationTransformKernel {
    public static func trellisTransform(
        _ input: MLXArray,
        rhtFactors: MLXArray,
        mixing: MLXArray,
        useMetal: Bool = true
    ) -> UzuTrellisTransformOutput {
        let dim = input.ndim > 0 ? input.dim(-1) : 0
        let batch = dim > 0 ? input.size / dim : 0
        guard useMetal,
              batch > 0,
              dim > 0,
              supportsTrellis(input, rhtFactors: rhtFactors, mixing: mixing)
        else {
            return referenceTrellisTransform(input, rhtFactors: rhtFactors, mixing: mixing)
        }
        let dims = MLXArray([UInt32(batch), UInt32(dim), 0, 0, 0, 0, 0, 0])
        let out = trellisKernel(
            [
                input.reshaped(batch, dim),
                rhtFactors.asType(.int32).reshaped(dim),
                mixing.asType(.float32).reshaped(-1),
                dims,
            ],
            template: [("T", input.dtype), ("DIM", dim)],
            grid: (512, batch, 1),
            threadGroup: (512, 1, 1),
            outputShapes: [[batch, dim], [batch, 4], [batch]],
            outputDTypes: [.int8, .float32, .float32]
        )
        let lead = Array(input.shape.dropLast())
        return UzuTrellisTransformOutput(
            activations: out[0].reshaped(input.shape),
            columnGroupSums: out[1].reshaped(lead + [4]),
            scales: out[2].reshaped(lead)
        )
    }
}

extension UzuActivationTransformKernel {
    private static func roundAwayFromZero(_ values: MLXArray) -> MLXArray {
        let f = values.asType(.float32)
        return MLX.where(f .>= 0, floor(f + 0.5), -floor(-f + 0.5))
    }

    private static func cpuOrGPU(_ dtypes: [DType?], _ body: () -> MLXArray) -> MLXArray {
        if Device.defaultDevice() == .gpu, dtypes.contains(.float64) {
            return Device.withDefaultDevice(.cpu, body)
        }
        return body()
    }

    public static func referenceTransformFP(
        _ input: MLXArray,
        rhtFactors: MLXArray?,
        bias: MLXArray? = nil,
        op: UzuActivationTransformOp = .inputRht,
        hadamardSize: Int = 32
    ) -> MLXArray {
        let elems = input.ndim > 0 ? input.dim(-1) : 0
        guard input.size > 0, elems > 0 else { return input }
        return cpuOrGPU([input.dtype, bias?.dtype]) {
            let lead = Array(input.shape.dropLast())
            var cur = input.asType(.float32).reshaped(-1, elems)
            if hadamardSize > 0 {
                let blocks = elems / hadamardSize
                let factors = (rhtFactors?.asType(.float32) ?? MLXArray.ones([elems], dtype: .float32))
                    .reshaped(1, blocks, hadamardSize)
                cur = cur.reshaped(-1, blocks, hadamardSize)
                if op != .outputRht { cur = cur * factors }
                cur = hadamardTransform(cur, scale: 1.0 / sqrt(Float(hadamardSize)))
                if op == .outputRht { cur = cur * factors }
                cur = cur.reshaped(-1, elems)
            }
            if let bias {
                if input.dtype == .bfloat16 {
                    cur = cur.asType(.bfloat16).asType(.float32)
                }
                cur = cur + bias.asType(.float32).reshaped(1, elems)
            }
            return cur.asType(input.dtype).reshaped(lead + [elems])
        }
    }

    public static func referenceQuantize(
        _ input: MLXArray,
        rhtFactors: MLXArray?,
        config: UzuActivationTransformConfig
    ) -> UzuActivationQuantizedOutput {
        let elems = input.ndim > 0 ? input.dim(-1) : 0
        let batch = elems > 0 ? input.size / elems : 0
        let lead = Array(input.shape.dropLast())
        let scaleGroups = elems / max(1, config.activationScaleGroupSize)
        let sumGroups = elems / max(1, config.sumGroupSize)
        guard batch > 0, elems > 0 else {
            return UzuActivationQuantizedOutput(
                quantized: MLXArray.zeros(input.shape, dtype: .int8),
                scales: MLXArray.zeros(lead + [scaleGroups], dtype: .float32),
                groupSums: config.op == .quantizeWithGroupSums
                    ? MLXArray.zeros(lead + [sumGroups], dtype: .int32)
                    : nil
            )
        }
        let transformed = applyRHTFloat32(
            input, rhtFactors: rhtFactors, hadamardSize: config.hadamardSize
        ).reshaped(batch, scaleGroups, config.activationScaleGroupSize)
        let absMax = abs(MLX.where(isNaN(transformed), MLXArray(Float(0)), transformed))
            .max(axis: -1, keepDims: true)
        let scales = MLX.where(isFinite(absMax) .&& (absMax .> 0), absMax / Float(127.0), MLXArray(Float(1.0)))
        let scaled = MLX.where(isNaN(transformed), MLXArray(Float(0)), transformed) / scales
        let qRaw = clip(roundAwayFromZero(scaled), min: Float(-127), max: Float(127))
            .asType(.int8).reshaped(batch, elems)
        let qOut = config.groupedByWeightNibble ? reorderGroupedByNibble(qRaw, batch: batch, elems: elems) : qRaw
        let groupSums: MLXArray? = config.op == .quantizeWithGroupSums
            ? sum(qRaw.asType(.int32).reshaped(batch, sumGroups, config.sumGroupSize), axis: -1).reshaped(lead + [sumGroups])
            : nil
        return UzuActivationQuantizedOutput(
            quantized: qOut.reshaped(input.shape),
            scales: scales.reshaped(lead + [scaleGroups]),
            groupSums: groupSums
        )
    }

    private static func applyRHTFloat32(
        _ input: MLXArray,
        rhtFactors: MLXArray?,
        hadamardSize: Int
    ) -> MLXArray {
        let elems = input.dim(-1)
        var cur = input.asType(.float32).reshaped(-1, elems)
        if hadamardSize > 0 {
            let blocks = elems / hadamardSize
            let factors = (rhtFactors?.asType(.float32) ?? MLXArray.ones([elems], dtype: .float32))
                .reshaped(1, blocks, hadamardSize)
            cur = cur.reshaped(-1, blocks, hadamardSize) * factors
            cur = hadamardTransform(cur, scale: 1.0 / sqrt(Float(hadamardSize))).reshaped(-1, elems)
        }
        return cur
    }

    private static func reorderGroupedByNibble(_ q: MLXArray, batch: Int, elems: Int) -> MLXArray {
        let grouped = q.reshaped(batch, elems / 8, 8)
        let idx = MLXArray([Int32(0), 4, 1, 5, 2, 6, 3, 7])
        return grouped.take(idx, axis: -1).reshaped(batch, elems)
    }

    public static func referencePackHalf(
        _ input: MLXArray,
        rhtFactors: MLXArray?,
        config: UzuActivationTransformConfig
    ) -> MLXArray {
        let elems = input.ndim > 0 ? input.dim(-1) : 0
        let batch = elems > 0 ? input.size / elems : 0
        let blockK = config.sumGroupSize
        let bits = config.weightBits
        let groupWords = 32 * (blockK / 8) + 16
        let totalWords = (elems / blockK) * groupWords
        let transformed = referenceTransformFP(
            input, rhtFactors: rhtFactors, op: .inputRht, hadamardSize: config.hadamardSize
        ).asType(.float32).reshaped(batch, elems)
        eval(transformed)
        let host = transformed.asArray(Float.self)
        var outWords = [UInt32](repeating: 0, count: totalWords)
        outWords.withUnsafeMutableBytes { rawPtr in
            let halves = rawPtr.bindMemory(to: Float16.self)
            let floats = rawPtr.bindMemory(to: Float.self)
            for row in 0 ..< batch {
                for first in stride(from: 0, to: elems, by: 4) {
                    let group = first / blockK
                    let k = first % blockK
                    let sumsOff = 32 * (blockK / 8)
                    let word = group * groupWords + packHalfWordOffset(k: k, row: row, blockK: blockK, bits: bits)
                    for i in 0 ..< 4 {
                        let clamped = max(-65504.0, min(65504.0, host[row * elems + first + i]))
                        let h = Float16(clamped)
                        halves[2 * (word + i) + (row & 1)] = h
                        let biasV = bits == 2 ? w2PairBias((k + i) & 7) : w4PairBias(i)
                        let sumBase = group * groupWords + sumsOff + row * 2
                        floats[sumBase] += Float(h)
                        floats[sumBase + 1] += biasV * Float(h)
                    }
                }
            }
        }
        return MLXArray(outWords, [totalWords])
    }
}

extension UzuActivationTransformKernel {
    private static func packHalfWordOffset(k: Int, row: Int, blockK: Int, bits: Int) -> Int {
        let steps = blockK / 8
        if bits == 2 {
            let octet = k / 8
            let fm = 2 * (octet / 4) + (octet & 1)
            let step = ((octet / 2) & 1) * 8 + (k & 7)
            return ((row / 2) * 8 + fm) * steps + step
        }
        let chunk = (k & 15) / 4
        let fm = blockK == 32 ? (k / 4) : ((k / 16) * 2 + (chunk & 1))
        let step = blockK == 32 ? (k & 3) : ((chunk / 2) * 4 + (k & 3))
        return ((row / 2) * 8 + fm) * steps + step
    }

    private static func w2PairBias(_ t: Int) -> Float {
        let mb = t < 5 ? 2 * t : 2 * t - 6
        return Float(1 << (10 - mb))
    }

    private static func w4PairBias(_ c: Int) -> Float {
        let off = 4 * min(c, 3)
        let pos = off + 4 <= 10 ? off : off - 6
        return Float(1 << (10 - pos))
    }

    public static func referenceTrellisTransform(
        _ input: MLXArray,
        rhtFactors: MLXArray,
        mixing: MLXArray
    ) -> UzuTrellisTransformOutput {
        let dim = input.ndim > 0 ? input.dim(-1) : 0
        let batch = dim > 0 ? input.size / dim : 0
        let lead = Array(input.shape.dropLast())
        guard batch > 0, dim > 0 else {
            return UzuTrellisTransformOutput(
                activations: MLXArray.zeros(input.shape, dtype: .int8),
                columnGroupSums: MLXArray.zeros(lead + [4], dtype: .float32),
                scales: MLXArray.zeros(lead, dtype: .float32)
            )
        }
        let hSize = dim & -dim
        let mixDim = dim / hSize
        let xF = input.asType(.float32).reshaped(batch, dim)
        let signed = (xF * rhtFactors.asType(.float32).reshaped(1, dim)).reshaped(batch, hSize, mixDim)
        let mixMat = mixing.asType(.float32).reshaped(mixDim, mixDim)
        let mixed = matmul(signed, mixMat.T)
        let transposed = mixed.transposed(0, 2, 1)
        let wht = hadamardTransform(transposed, scale: 1.0 / sqrt(Float(hSize)))
        let rotated = wht.transposed(0, 2, 1).asType(.bfloat16).asType(.float32).reshaped(batch, dim)
        let rowMax = abs(rotated).max(axis: -1, keepDims: true)
        let scales = MLX.where(isFinite(rowMax) .&& (rowMax .> 0), rowMax / Float(127.0), MLXArray(Float(1.0)))
        let q = clip(roundAwayFromZero(rotated / scales), min: Float(-127), max: Float(127)).asType(.int8)
        let qByPhase = q.asType(.float32).reshaped(batch, dim / 4, 4)
        let colGroupSums = sum(qByPhase, axis: 1).reshaped(lead + [4])
        return UzuTrellisTransformOutput(
            activations: q.reshaped(input.shape),
            columnGroupSums: colGroupSums,
            scales: scales.reshaped(lead)
        )
    }
}
