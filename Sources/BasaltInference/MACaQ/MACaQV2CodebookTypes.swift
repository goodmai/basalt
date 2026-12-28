import BasaltCore
import Foundation
import MLX

public struct VectorCodebookV2Weights {
    public let codes: MLXArray
    public let scales: MLXArray
    public let codebook: MLXArray
    public let groupSize: Int
    public let columns: Int
    public let layout: MACaQVQLayout

    public init(
        codes: MLXArray,
        scales: MLXArray,
        codebook: MLXArray,
        groupSize: Int = 64,
        columns: Int,
        layout: MACaQVQLayout
    ) {
        self.codes = codes
        self.scales = scales
        self.codebook = codebook
        self.groupSize = groupSize
        self.columns = columns
        self.layout = layout
    }
}

package enum VectorCodebookV2Codec {
    package static func pack(
        _ indices: MLXArray,
        layout: MACaQVQLayout,
        columns: Int
    ) throws(BasaltError) -> MLXArray {
        let wordsPerRow = try layout.physicalWordsPerRow(columns: columns)
        let numVecs = columns / layout.vectorDim
        guard indices.ndim >= 1, indices.dim(-1) == numVecs, indices.dtype.isInteger else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "expected integer indices with trailing dim \(numVecs), got \(indices.dtype) \(indices.shape)")
        }
        switch layout {
        case .singleU16, .residual2x8:
            try validateCodeRange(indices, maxValue: 0xFFFF, layout: layout)
            return pack16(indices, numVecs: numVecs, wordsPerRow: wordsPerRow)
        case .singleU8, .dim2U8:
            try validateCodeRange(indices, maxValue: 0xFF, layout: layout)
            return pack8(indices, numVecs: numVecs, wordsPerRow: wordsPerRow)
        case .sign4U8, .sign4U9:
            let maxWord = UInt32((1 << layout.bitsPerCodeWord) - 1)
            try validateCodeRange(indices, maxValue: maxWord, layout: layout)
            return try MACaQSignFactoredVQ.packSign4(indices, layout: layout)
        }
    }

    package static func unpack(
        _ packed: MLXArray,
        layout: MACaQVQLayout,
        columns: Int
    ) throws(BasaltError) -> MLXArray {
        let wordsPerRow = try layout.physicalWordsPerRow(columns: columns)
        let numVecs = columns / layout.vectorDim
        guard packed.ndim >= 1, packed.dtype == .uint32, packed.dim(-1) == wordsPerRow else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "expected uint32 packed codes with trailing dim \(wordsPerRow), got \(packed.dtype) \(packed.shape)")
        }
        try validateTailBits(packed, layout: layout, columns: columns)
        switch layout {
        case .singleU16, .residual2x8:
            return unpack16(packed, numVecs: numVecs, wordsPerRow: wordsPerRow)
        case .singleU8, .dim2U8:
            return unpack8(packed, numVecs: numVecs, wordsPerRow: wordsPerRow)
        case .sign4U8, .sign4U9:
            return try unpackSign4CodeWords(packed, columns: columns, layout: layout)
        }
    }

    package static func dequantize(
        _ weights: VectorCodebookV2Weights,
        dtype: DType? = nil
    ) throws(BasaltError) -> MLXArray {
        try onCPUIfFloat64([weights.codes.dtype, weights.scales.dtype, weights.codebook.dtype, dtype]) { () throws(BasaltError) -> MLXArray in
            let layout = weights.layout
            let wordsPerRow = try validateColumnsAndGroup(
                columns: weights.columns, groupSize: weights.groupSize, layout: layout)
            guard (2 ... 3).contains(weights.codes.ndim),
                  weights.codes.dtype == .uint32,
                  weights.codes.dim(-1) == wordsPerRow else {
                throw .modelConfigurationInvalid(
                    path: layout.rawValue,
                    reason: "invalid V2 VQ codes \(weights.codes.dtype) \(weights.codes.shape) for words \(wordsPerRow)")
            }
            let leading = Array(weights.codes.shape.dropLast())
            let groups = weights.columns / weights.groupSize
            guard weights.scales.shape == leading + [groups] else {
                throw .modelConfigurationInvalid(
                    path: layout.rawValue,
                    reason: "invalid V2 VQ scales shape \(weights.scales.shape), expected \(leading + [groups])")
            }
            let experts: Int? = weights.codes.ndim == 3 ? weights.codes.dim(0) : nil
            let cbInfo = try validateCodebookShape(weights.codebook, layout: layout, experts: experts)
            let targetDType = dtype ?? weights.scales.dtype
            guard weights.codes.size > 0 else {
                return MLXArray.zeros(leading + [weights.columns], dtype: targetDType)
            }
            switch layout {
            case .singleU16, .singleU8, .dim2U8:
                return try dequantizeSingleTable(weights, info: cbInfo, dtype: targetDType)
            case .residual2x8:
                return try dequantizeResidual2x8(weights, info: cbInfo, dtype: targetDType)
            case .sign4U8, .sign4U9:
                return try dequantizeSign4(weights, perExpert: cbInfo.perExpert, dtype: targetDType)
            }
        }
    }

    package static func quantize(
        _ weight: MLXArray,
        codebook: MLXArray,
        groupSize: Int = 64,
        layout: MACaQVQLayout
    ) throws(BasaltError) -> VectorCodebookV2Weights {
        try onCPUIfFloat64([weight.dtype, codebook.dtype]) { () throws(BasaltError) -> VectorCodebookV2Weights in
            guard (2 ... 3).contains(weight.ndim) else {
                throw .modelConfigurationInvalid(
                    path: layout.rawValue,
                    reason: "V2 VQ quantize requires 2D or 3D weight, got rank \(weight.ndim)")
            }
            let columns = weight.dim(-1)
            let wordsPerRow = try validateColumnsAndGroup(columns: columns, groupSize: groupSize, layout: layout)
            let experts: Int? = weight.ndim == 3 ? weight.dim(0) : nil
            let cbInfo = try validateCodebookShape(codebook, layout: layout, experts: experts)
            let leading = Array(weight.shape.dropLast())
            let outDType: DType = codebook.dtype.isFloatingPoint ? codebook.dtype : .bfloat16
            guard weight.size > 0 else {
                return VectorCodebookV2Weights(
                    codes: MLXArray.zeros(leading + [wordsPerRow], dtype: .uint32),
                    scales: MLXArray.zeros(leading + [columns / groupSize], dtype: outDType),
                    codebook: codebook.asType(outDType),
                    groupSize: groupSize,
                    columns: columns,
                    layout: layout)
            }
            if let expertCount = experts {
                var codeSlices: [MLXArray] = []
                var scaleSlices: [MLXArray] = []
                codeSlices.reserveCapacity(expertCount)
                scaleSlices.reserveCapacity(expertCount)
                for e in 0 ..< expertCount {
                    let cb = cbInfo.perExpert ? codebook[e] : codebook
                    let q = try quantize2D(weight[e], codebook: cb, groupSize: groupSize, layout: layout, outDType: outDType)
                    codeSlices.append(q.codes)
                    scaleSlices.append(q.scales)
                }
                return VectorCodebookV2Weights(
                    codes: stacked(codeSlices, axis: 0),
                    scales: stacked(scaleSlices, axis: 0),
                    codebook: codebook.asType(outDType),
                    groupSize: groupSize,
                    columns: columns,
                    layout: layout)
            }
            return try quantize2D(weight, codebook: codebook, groupSize: groupSize, layout: layout, outDType: outDType)
        }
    }
}

private extension VectorCodebookV2Codec {
    struct CodebookShapeInfo {
        let entries: Int
        let perExpert: Bool
    }

    static func onCPUIfFloat64<T>(
        _ dtypes: [DType?],
        _ body: () throws(BasaltError) -> T
    ) throws(BasaltError) -> T {
        guard Device.defaultDevice() == .gpu, dtypes.contains(.float64) else {
            return try body()
        }
        let outcome: Result<T, BasaltError> = Device.withDefaultDevice(.cpu) {
            do throws(BasaltError) { return .success(try body()) }
            catch { return .failure(error) }
        }
        return try outcome.get()
    }

    static func validateColumnsAndGroup(
        columns: Int, groupSize: Int, layout: MACaQVQLayout
    ) throws(BasaltError) -> Int {
        guard VectorCodebookMetal.groupSizes.contains(groupSize) else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "V2 VQ groupSize must be in {32, 64, 128}, got \(groupSize)")
        }
        guard columns > 0, columns.isMultiple(of: groupSize), columns.isMultiple(of: layout.vectorDim) else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "V2 VQ columns \(columns) must be positive and divisible by groupSize \(groupSize) and vectorDim \(layout.vectorDim)")
        }
        return try layout.physicalWordsPerRow(columns: columns)
    }

    static func validateCodebookShape(
        _ codebook: MLXArray, layout: MACaQVQLayout, experts: Int?
    ) throws(BasaltError) -> CodebookShapeInfo {
        let shape = codebook.shape
        let baseRank = layout.numCodebooks > 1 ? 3 : 2
        if shape.count == baseRank {
            let entries = shape[baseRank - 2]
            if layout.expectedCodebookEntries.contains(entries), shape == layout.codebookShape(entries: entries) {
                return CodebookShapeInfo(entries: entries, perExpert: false)
            }
        } else if let experts, shape.count == baseRank + 1 {
            let entries = shape[baseRank - 1]
            if layout.expectedCodebookEntries.contains(entries),
               shape == layout.codebookShape(entries: entries, experts: experts) {
                return CodebookShapeInfo(entries: entries, perExpert: true)
            }
        }
        throw .modelConfigurationInvalid(
            path: layout.rawValue,
            reason: "codebook for \(layout.rawValue) has incompatible shape \(shape)")
    }

    static func validateCodeRange(
        _ indices: MLXArray, maxValue: UInt32, layout: MACaQVQLayout
    ) throws(BasaltError) {
        guard indices.size > 0 else { return }
        if indices.dtype == .uint8, maxValue >= 0xFF { return }
        if indices.dtype == .uint16, maxValue >= 0xFFFF { return }
        let outOfRange: MLXArray
        if indices.dtype.isSignedInteger {
            outOfRange = ((indices .< Int64(0)) .|| (indices .> Int64(maxValue))).any()
        } else {
            outOfRange = (indices .> maxValue).any()
        }
        eval(outOfRange)
        guard !outOfRange.item(Bool.self) else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "VQ code index exceeds valid range 0...\(maxValue)")
        }
    }

    static func validateTailBits(
        _ packed: MLXArray, layout: MACaQVQLayout, columns: Int
    ) throws(BasaltError) {
        let numVecs = columns / layout.vectorDim
        let usedBits = UInt64(numVecs) * UInt64(layout.bitsPerCodeWord)
        let rem = Int(usedBits % 32)
        guard rem != 0, packed.size > 0 else { return }
        let tailMask = ~((UInt32(1) << UInt32(rem)) - UInt32(1))
        let lastWord = packed[.ellipsis, packed.dim(-1) - 1]
        let bad = ((lastWord & tailMask) .!= UInt32(0)).any()
        eval(bad)
        guard !bad.item(Bool.self) else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "packed VQ codes contain non-zero unused tail bits")
        }
    }
}

private extension VectorCodebookV2Codec {
    static func pack16(_ indices: MLXArray, numVecs: Int, wordsPerRow: Int) -> MLXArray {
        let leading = Array(indices.shape.dropLast())
        var u32 = indices.asType(.uint32)
        let pad = wordsPerRow * 2 - numVecs
        if pad > 0 {
            u32 = concatenated([u32, MLXArray.zeros(leading + [pad], dtype: .uint32)], axis: -1)
        }
        let pairs = u32.reshaped(leading + [wordsPerRow, 2])
        return (pairs[.ellipsis, 0] & UInt32(0xFFFF)) | ((pairs[.ellipsis, 1] & UInt32(0xFFFF)) << UInt32(16))
    }

    static func pack8(_ indices: MLXArray, numVecs: Int, wordsPerRow: Int) -> MLXArray {
        let leading = Array(indices.shape.dropLast())
        var u32 = indices.asType(.uint32)
        let pad = wordsPerRow * 4 - numVecs
        if pad > 0 {
            u32 = concatenated([u32, MLXArray.zeros(leading + [pad], dtype: .uint32)], axis: -1)
        }
        let quads = u32.reshaped(leading + [wordsPerRow, 4])
        let b0 = quads[.ellipsis, 0] & UInt32(0xFF)
        let b1 = (quads[.ellipsis, 1] & UInt32(0xFF)) << UInt32(8)
        let b2 = (quads[.ellipsis, 2] & UInt32(0xFF)) << UInt32(16)
        let b3 = (quads[.ellipsis, 3] & UInt32(0xFF)) << UInt32(24)
        return b0 | b1 | b2 | b3
    }

    static func unpack16(_ packed: MLXArray, numVecs: Int, wordsPerRow: Int) -> MLXArray {
        let leading = Array(packed.shape.dropLast())
        let lo = (packed & UInt32(0xFFFF)).expandedDimensions(axis: -1)
        let hi = (packed >> UInt32(16)).expandedDimensions(axis: -1)
        let wide = concatenated([lo, hi], axis: -1).reshaped(leading + [wordsPerRow * 2])
        let trimmed = wordsPerRow * 2 == numVecs ? wide : wide[.ellipsis, 0 ..< numVecs]
        return trimmed.asType(.uint16)
    }

    static func unpack8(_ packed: MLXArray, numVecs: Int, wordsPerRow: Int) -> MLXArray {
        let leading = Array(packed.shape.dropLast())
        let b0 = (packed & UInt32(0xFF)).expandedDimensions(axis: -1)
        let b1 = ((packed >> UInt32(8)) & UInt32(0xFF)).expandedDimensions(axis: -1)
        let b2 = ((packed >> UInt32(16)) & UInt32(0xFF)).expandedDimensions(axis: -1)
        let b3 = ((packed >> UInt32(24)) & UInt32(0xFF)).expandedDimensions(axis: -1)
        let wide = concatenated([b0, b1, b2, b3], axis: -1).reshaped(leading + [wordsPerRow * 4])
        let trimmed = wordsPerRow * 4 == numVecs ? wide : wide[.ellipsis, 0 ..< numVecs]
        return trimmed.asType(.uint8)
    }

    static func unpackSign4CodeWords(
        _ packed: MLXArray, columns: Int, layout: MACaQVQLayout
    ) throws(BasaltError) -> MLXArray {
        _ = try MACaQSignFactoredVQ.unpackSign4(packed, columns: columns, layout: layout)
        let numVecs = columns / layout.vectorDim
        guard packed.size > 0 else {
            return MLXArray.zeros(Array(packed.shape.dropLast()) + [numVecs], dtype: .uint16)
        }
        let wordsPerRow = try layout.physicalWordsPerRow(columns: columns)
        let width = layout.bitsPerCodeWord
        let mask = UInt32((1 << width) - 1)
        var wordIdx: [Int32] = []
        var nextIdx: [Int32] = []
        var shifts: [UInt32] = []
        var hiShifts: [UInt32] = []
        var crosses: [Bool] = []
        wordIdx.reserveCapacity(numVecs)
        nextIdx.reserveCapacity(numVecs)
        shifts.reserveCapacity(numVecs)
        hiShifts.reserveCapacity(numVecs)
        crosses.reserveCapacity(numVecs)
        for v in 0 ..< numVecs {
            let bitPos = v * width
            let w = bitPos >> 5
            let s = bitPos & 31
            let cross = s + width > 32
            wordIdx.append(Int32(w))
            nextIdx.append(Int32(min(w + 1, wordsPerRow - 1)))
            shifts.append(UInt32(s))
            hiShifts.append(cross ? UInt32(32 - s) : UInt32(0))
            crosses.append(cross)
        }
        let wLo = packed.take(MLXArray(wordIdx), axis: -1) >> MLXArray(shifts)
        let wHi = which(
            MLXArray(crosses),
            packed.take(MLXArray(nextIdx), axis: -1) << MLXArray(hiShifts),
            MLXArray(UInt32(0)))
        return ((wLo | wHi) & mask).asType(.uint16)
    }
}

private extension VectorCodebookV2Codec {
    static func dequantizeSingleTable(
        _ weights: VectorCodebookV2Weights,
        info: CodebookShapeInfo,
        dtype: DType
    ) throws(BasaltError) -> MLXArray {
        let layout = weights.layout
        let unpacked = try unpack(weights.codes, layout: layout, columns: weights.columns)
        let leading = Array(weights.codes.shape.dropLast())
        let groups = weights.columns / weights.groupSize
        let vecDim = layout.vectorDim
        let vecsPerGroup = weights.groupSize / vecDim
        let cb = weights.codebook.asType(.float32)
        let clamped = minimum(unpacked.asType(.int32), Int32(info.entries - 1))
            .reshaped(leading + [groups, vecsPerGroup])
        let gathered: MLXArray
        if info.perExpert {
            let experts = weights.codes.dim(0)
            let offsets = (MLXArray(0 ..< experts).asType(.int32) * Int32(info.entries)).reshaped(experts, 1, 1, 1)
            gathered = cb.reshaped(experts * info.entries, vecDim).take(clamped + offsets, axis: 0)
        } else {
            gathered = cb.reshaped(info.entries, vecDim).take(clamped, axis: 0)
        }
        let restored = gathered.reshaped(leading + [groups, weights.groupSize])
            * weights.scales.asType(.float32).expandedDimensions(axis: -1)
        return restored.reshaped(leading + [weights.columns]).asType(dtype)
    }

    static func dequantizeResidual2x8(
        _ weights: VectorCodebookV2Weights,
        info: CodebookShapeInfo,
        dtype: DType
    ) throws(BasaltError) -> MLXArray {
        let unpacked = try unpack(weights.codes, layout: .residual2x8, columns: weights.columns).asType(.uint32)
        let leading = Array(weights.codes.shape.dropLast())
        let groups = weights.columns / weights.groupSize
        let vecsPerGroup = weights.groupSize / 4
        let c0 = (unpacked & UInt32(0xFF)).asType(.int32).reshaped(leading + [groups, vecsPerGroup])
        let c1 = ((unpacked >> UInt32(8)) & UInt32(0xFF)).asType(.int32).reshaped(leading + [groups, vecsPerGroup])
        let cb = weights.codebook.asType(.float32)
        let v0: MLXArray
        let v1: MLXArray
        if info.perExpert {
            let experts = weights.codes.dim(0)
            let offsets = (MLXArray(0 ..< experts).asType(.int32) * Int32(info.entries)).reshaped(experts, 1, 1, 1)
            let cb0 = cb[0..., 0, 0..., 0...].reshaped(experts * info.entries, 4)
            let cb1 = cb[0..., 1, 0..., 0...].reshaped(experts * info.entries, 4)
            v0 = cb0.take(c0 + offsets, axis: 0)
            v1 = cb1.take(c1 + offsets, axis: 0)
        } else {
            v0 = cb[0].take(c0, axis: 0)
            v1 = cb[1].take(c1, axis: 0)
        }
        let summed = (v0 + v1).reshaped(leading + [groups, weights.groupSize])
        let restored = summed * weights.scales.asType(.float32).expandedDimensions(axis: -1)
        return restored.reshaped(leading + [weights.columns]).asType(dtype)
    }

    static func dequantizeSign4(
        _ weights: VectorCodebookV2Weights,
        perExpert: Bool,
        dtype: DType
    ) throws(BasaltError) -> MLXArray {
        try validateTailBits(weights.codes, layout: weights.layout, columns: weights.columns)
        if weights.codes.ndim == 2 {
            return try MACaQSignFactoredVQ.dequantizeSign4(
                codes: weights.codes, scales: weights.scales, codebook: weights.codebook,
                groupSize: weights.groupSize, layout: weights.layout, dtype: dtype)
        }
        let experts = weights.codes.dim(0)
        var slices: [MLXArray] = []
        slices.reserveCapacity(experts)
        for e in 0 ..< experts {
            let cb = perExpert ? weights.codebook[e] : weights.codebook
            let slice = try MACaQSignFactoredVQ.dequantizeSign4(
                codes: weights.codes[e], scales: weights.scales[e], codebook: cb,
                groupSize: weights.groupSize, layout: weights.layout, dtype: dtype)
            slices.append(slice)
        }
        return stacked(slices, axis: 0)
    }

    static func normalizeGroups(
        _ weight: MLXArray, groupSize: Int, outDType: DType
    ) -> (normalized: MLXArray, scales: MLXArray) {
        let groups = weight.asType(.float32).reshaped(-1, groupSize)
        let rms = sqrt(mean(groups * groups, axis: -1, keepDims: true))
        let rawScale = maximum(rms, MLXArray(Float(1e-6)))
        let scales = minimum(rawScale, Float(Float16.greatestFiniteMagnitude)).asType(outDType)
        let scaleF = scales.asType(.float32)
        let safeScale = which(scaleF .> Float(1e-12), scaleF, Float(1))
        return (groups / safeScale, scales)
    }

    static func quantize2D(
        _ weight: MLXArray,
        codebook: MLXArray,
        groupSize: Int,
        layout: MACaQVQLayout,
        outDType: DType
    ) throws(BasaltError) -> VectorCodebookV2Weights {
        let rows = weight.dim(0)
        let columns = weight.dim(1)
        switch layout {
        case .sign4U8, .sign4U9:
            let (codes, scales) = try MACaQSignFactoredVQ.quantizeSign4(
                weight, codebook: codebook, groupSize: groupSize, layout: layout)
            return VectorCodebookV2Weights(
                codes: codes, scales: scales, codebook: codebook.asType(outDType),
                groupSize: groupSize, columns: columns, layout: layout)
        case .residual2x8:
            let (normGroups, scales) = normalizeGroups(weight, groupSize: groupSize, outDType: outDType)
            let normVecs = normGroups.reshaped(-1, 4)
            let cb0 = codebook[0]
            let cb1 = codebook[1]
            let c0 = VectorCodebookMetal.assignNearestVectors(normVecs, codebook: cb0)
            let approx0 = cb0.asType(.float32).take(c0.asType(.int32), axis: 0)
            let c1 = VectorCodebookMetal.assignNearestVectors(normVecs - approx0, codebook: cb1)
            let code16 = (c0.asType(.uint32) & UInt32(0xFF)) | ((c1.asType(.uint32) & UInt32(0xFF)) << UInt32(8))
            let packed = try pack(code16.reshaped(rows, columns / 4), layout: .residual2x8, columns: columns)
            return VectorCodebookV2Weights(
                codes: packed, scales: scales.reshaped(rows, columns / groupSize),
                codebook: codebook.asType(outDType), groupSize: groupSize, columns: columns, layout: .residual2x8)
        case .singleU16, .singleU8, .dim2U8:
            let (normGroups, scales) = normalizeGroups(weight, groupSize: groupSize, outDType: outDType)
            let normVecs = normGroups.reshaped(-1, layout.vectorDim)
            let idx = VectorCodebookMetal.assignNearestVectors(normVecs, codebook: codebook)
            let packed = try pack(idx.reshaped(rows, columns / layout.vectorDim), layout: layout, columns: columns)
            return VectorCodebookV2Weights(
                codes: packed, scales: scales.reshaped(rows, columns / groupSize),
                codebook: codebook.asType(outDType), groupSize: groupSize, columns: columns, layout: layout)
        }
    }
}

extension MACaQQuantizedLinear {
    func dispatchVectorCodebook(_ rotated: MLXArray, codebook: MLXArray) -> MLXArray {
        if vqLayout != .singleU16 {
            let cols = scales.dim(-1) * groupSize
            let weights = VectorCodebookV2Weights(
                codes: weight, scales: scales, codebook: codebook,
                groupSize: groupSize, columns: cols, layout: vqLayout)
            return VectorCodebookMetal.matmulV2(rotated, weights: weights, training: training || !useVectorCodebookKernel)
        }
        let vqWeights = VectorCodebookWeights(codes: weight, scales: scales, codebook: codebook, groupSize: groupSize)
        return VectorCodebookMetal.matmul(rotated, weights: vqWeights, training: training || !useVectorCodebookKernel)
    }

    func dequantizedVectorCodebook(codebook: MLXArray) -> MLXArray {
        if vqLayout != .singleU16 {
            let cols = scales.dim(-1) * groupSize
            let weights = VectorCodebookV2Weights(
                codes: weight, scales: scales, codebook: codebook,
                groupSize: groupSize, columns: cols, layout: vqLayout)
            do {
                return try VectorCodebookV2Codec.dequantize(weights, dtype: .float32)
            } catch {
                preconditionFailure("MACaQQuantizedLinear v2 VQ (\(vqLayout.rawValue)) dequantize failed: \(error)")
            }
        }
        let vqWeights = VectorCodebookWeights(codes: weight, scales: scales, codebook: codebook, groupSize: groupSize)
        return VectorCodebookMetal.dequantized(vqWeights, dtype: .float32)
    }
}

extension MACaQSwitchLinear {
    static func placeholderBuffers(
        geo: MACaQSwitchGeometry, existingBias: MLXArray?, spec: MACaQLayerSpec
    ) -> (packed: MACaQPackedWeights, bias: MLXArray?, preScale: MLXArray) {
        let groups = geo.inputs / spec.groupSize
        let sType = spec.resolvedScaleDType
        let weight = MLXArray.zeros([geo.experts, geo.outputs, spec.placeholderWeightWords(columns: geo.inputs)], dtype: .uint32)
        let scales = MLXArray.zeros([geo.experts, geo.outputs, groups], dtype: sType)
        let biases = (spec.quantizationMode == .affine && spec.codebookSize == nil)
            ? MLXArray.zeros([geo.experts, geo.outputs, groups], dtype: sType) : nil
        let bias = (spec.hasBias ?? (existingBias != nil))
            ? (existingBias ?? MLXArray.zeros([geo.experts, geo.outputs], dtype: .bfloat16)) : nil
        let pre = MLXArray.ones((spec.perExpertPreScale == true) ? [geo.experts, geo.inputs] : [geo.inputs], dtype: .bfloat16)
        let levels = placeholderLevels(experts: geo.experts, spec: spec)
        let codebook = spec.placeholderCodebook(experts: geo.experts)
        return (MACaQPackedWeights(weight: weight, scales: scales, biases: biases, levels: levels, codebook: codebook), bias, pre)
    }

    private static func placeholderLevels(experts: Int, spec: MACaQLayerSpec) -> MLXArray? {
        if spec.perExpertLevels == true { return MLXArray.zeros([experts, LearnedLevelsMetal.levelCount], dtype: .bfloat16) }
        if spec.levels == true { return MLXArray.zeros([LearnedLevelsMetal.levelCount], dtype: .bfloat16) }
        return nil
    }

    func dispatchVectorCodebook(
        _ rotated: MLXArray, indices: MLXArray, weight: MLXArray, codebook: MLXArray
    ) -> MLXArray {
        if vqLayout != .singleU16 {
            let cols = scales.dim(-1) * groupSize
            let weights = VectorCodebookV2Weights(
                codes: weight, scales: scales, codebook: codebook,
                groupSize: groupSize, columns: cols, layout: vqLayout)
            return VectorCodebookMetal.gatherMatmulV2(
                rotated, weights: weights, rhsIndices: indices, training: training || !useVectorCodebookKernel)
        }
        let vqWeights = VectorCodebookWeights(codes: weight, scales: scales, codebook: codebook, groupSize: groupSize)
        return VectorCodebookMetal.gatherMatmul(
            rotated, weights: vqWeights, rhsIndices: indices, training: training || !useVectorCodebookKernel)
    }
}
