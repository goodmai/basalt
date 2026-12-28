import BasaltCore
import Foundation
import MLX

package enum MACaQSignFactoredVQ {
    package static func packSign4(
        _ codeWords: MLXArray,
        layout: MACaQVQLayout
    ) throws(BasaltError) -> MLXArray {
        try validateSignedLayout(layout, operation: "packSign4")
        guard codeWords.ndim >= 1 else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "codeWords must have rank >= 1, got \(codeWords.ndim)")
        }
        guard codeWords.dtype.isInteger else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "codeWords must have integer dtype, got \(codeWords.dtype)")
        }
        let numVecs = codeWords.dim(-1)
        guard numVecs > 0, numVecs <= Int(Int32.max) else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "codeWords last dimension \(numVecs) must be in 1...\(Int32.max)")
        }
        let (columns, colOverflow) = numVecs.multipliedReportingOverflow(by: layout.vectorDim)
        guard !colOverflow else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "columns overflow for \(numVecs) vectors")
        }
        let wordsPerRow = try layout.physicalWordsPerRow(columns: columns)
        let leading = Array(codeWords.shape.dropLast())
        guard codeWords.size > 0 else {
            return MLXArray.zeros(leading + [wordsPerRow], dtype: .uint32)
        }
        return packSign4Unchecked(codeWords, wordsPerRow: wordsPerRow, layout: layout)
    }

    package static func unpackSign4(
        _ packed: MLXArray,
        columns: Int,
        layout: MACaQVQLayout
    ) throws(BasaltError) -> (indices: MLXArray, signs: MLXArray) {
        let numVecs = try validateUnpackInputs(packed, columns: columns, layout: layout)
        let leading = Array(packed.shape.dropLast())
        guard packed.size > 0 else {
            return (
                MLXArray.zeros(leading + [numVecs], dtype: .uint16),
                MLXArray.zeros(leading + [numVecs, layout.vectorDim], dtype: .float32)
            )
        }
        return unpackSign4Unchecked(packed, numVecs: numVecs, layout: layout)
    }

    package static func dequantizeSign4(
        codes: MLXArray,
        scales: MLXArray,
        codebook: MLXArray,
        groupSize: Int,
        layout: MACaQVQLayout,
        dtype: DType
    ) throws(BasaltError) -> MLXArray {
        try validateSignedLayout(layout, operation: "dequantizeSign4")
        try validateGroupSize(groupSize, layout: layout)
        guard codes.ndim >= 1, scales.ndim == codes.ndim else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "codes rank \(codes.ndim) and scales rank \(scales.ndim) must match and be >= 1")
        }
        let leading = Array(codes.shape.dropLast())
        guard Array(scales.shape.dropLast()) == leading else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "scales leading shape \(Array(scales.shape.dropLast())) does not match codes \(leading)")
        }
        let groups = scales.dim(-1)
        let (columns, colOverflow) = groups.multipliedReportingOverflow(by: groupSize)
        guard groups > 0, !colOverflow else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "invalid scales group count \(groups) for groupSize \(groupSize)")
        }
        _ = try validateUnpackInputs(codes, columns: columns, layout: layout)
        try validateCodebook(codebook, tensorShape: codes.shape, layout: layout)
        guard codes.size > 0 else {
            return MLXArray.zeros(leading + [columns], dtype: dtype)
        }
        return onCPUIfFloat64([scales.dtype, codebook.dtype, dtype]) {
            dequantizeSign4Unchecked(
                codes: codes, scales: scales, codebook: codebook,
                groupSize: groupSize, layout: layout, dtype: dtype)
        }
    }

    package static func quantizeSign4(
        _ weight: MLXArray,
        codebook: MLXArray,
        groupSize: Int,
        layout: MACaQVQLayout
    ) throws(BasaltError) -> (codes: MLXArray, scales: MLXArray) {
        try validateSignedLayout(layout, operation: "quantizeSign4")
        try validateGroupSize(groupSize, layout: layout)
        guard weight.ndim >= 2 else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "weight must have rank >= 2, got \(weight.ndim)")
        }
        let columns = weight.dim(-1)
        guard columns > 0, columns.isMultiple(of: groupSize), columns.isMultiple(of: layout.vectorDim) else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "weight columns \(columns) must be positive and divisible by groupSize \(groupSize)")
        }
        let wordsPerRow = try layout.physicalWordsPerRow(columns: columns)
        let numVecs = columns / layout.vectorDim
        guard numVecs <= Int(Int32.max) else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "vector count \(numVecs) exceeds Int32")
        }
        try validateCodebook(codebook, tensorShape: weight.shape, layout: layout)
        let leading = Array(weight.shape.dropLast())
        guard weight.size > 0 else {
            return (
                MLXArray.zeros(leading + [wordsPerRow], dtype: .uint32),
                MLXArray.zeros(leading + [columns / groupSize], dtype: .bfloat16)
            )
        }
        return onCPUIfFloat64([weight.dtype, codebook.dtype]) {
            quantizeSign4Unchecked(
                weight, codebook: codebook, groupSize: groupSize,
                wordsPerRow: wordsPerRow, layout: layout)
        }
    }

    package static func fitUnsignedCodebook(
        _ weight: MLXArray,
        groupSize: Int,
        layout: MACaQVQLayout,
        maxSamples: Int = 262_144,
        seed: UInt64 = 0
    ) -> MLXArray {
        let targetK = layout.expectedCodebookEntries.lowerBound
        guard layout.isSigned, groupSize > 0, groupSize.isMultiple(of: layout.vectorDim),
              weight.size > 0, weight.size.isMultiple(of: groupSize) else {
            return MLXArray.zeros([targetK, layout.vectorDim], dtype: .bfloat16)
        }
        return onCPUIfFloat64([weight.dtype]) {
            fitUnsignedCodebookUnchecked(
                weight, groupSize: groupSize, targetK: targetK,
                vectorDim: layout.vectorDim, maxSamples: maxSamples, seed: seed)
        }
    }
}

private struct Sign4PackSlot {
    let indices: [Int32]
    let rShifts: [UInt32]
    let lShifts: [UInt32]
    let masks: [UInt32]
    let hasActive: Bool
}

private extension MACaQSignFactoredVQ {
    static func onCPUIfFloat64<T>(_ dtypes: [DType], _ body: () -> T) -> T {
        Device.defaultDevice() == .gpu && dtypes.contains(.float64) ? Device.withDefaultDevice(.cpu, body) : body()
    }

    static func validateSignedLayout(_ layout: MACaQVQLayout, operation: String) throws(BasaltError) {
        guard layout.isSigned else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "\(operation) requires sign4_u8 or sign4_u9, got \(layout.rawValue)")
        }
    }

    static func validateGroupSize(_ groupSize: Int, layout: MACaQVQLayout) throws(BasaltError) {
        guard VectorCodebookMetal.groupSizes.contains(groupSize) else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "groupSize \(groupSize) must be one of 32, 64, or 128")
        }
    }

    static func validateUnpackInputs(
        _ packed: MLXArray,
        columns: Int,
        layout: MACaQVQLayout
    ) throws(BasaltError) -> Int {
        try validateSignedLayout(layout, operation: "unpackSign4")
        guard columns > 0, columns.isMultiple(of: layout.vectorDim) else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "columns \(columns) must be positive and divisible by \(layout.vectorDim)")
        }
        let expectedWords = try layout.physicalWordsPerRow(columns: columns)
        guard packed.ndim >= 1 else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "packed codes must have rank >= 1, got \(packed.ndim)")
        }
        guard packed.dtype == .uint32 else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "packed codes must have uint32 dtype, got \(packed.dtype)")
        }
        guard packed.dim(-1) == expectedWords else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "packed word count \(packed.dim(-1)) does not match expected \(expectedWords) for columns \(columns)")
        }
        let numVecs = columns / layout.vectorDim
        guard numVecs <= Int(Int32.max) else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "vector count \(numVecs) exceeds Int32")
        }
        return numVecs
    }

    static func validateCodebook(
        _ codebook: MLXArray,
        tensorShape: [Int],
        layout: MACaQVQLayout
    ) throws(BasaltError) {
        if codebook.ndim == 2 {
            guard layout.expectedCodebookEntries.contains(codebook.dim(0)),
                  codebook.dim(1) == layout.vectorDim else {
                throw .modelConfigurationInvalid(
                    path: layout.rawValue,
                    reason: "codebook shape \(codebook.shape) must be [\(layout.expectedCodebookEntries.lowerBound), \(layout.vectorDim)]")
            }
            return
        }
        guard codebook.ndim == 3,
              tensorShape.count == 3,
              codebook.dim(0) == tensorShape[0],
              layout.expectedCodebookEntries.contains(codebook.dim(1)),
              codebook.dim(2) == layout.vectorDim else {
            throw .modelConfigurationInvalid(
                path: layout.rawValue,
                reason: "codebook shape \(codebook.shape) incompatible with tensor shape \(tensorShape)")
        }
    }
}

private extension MACaQSignFactoredVQ {
    static func makePackSlot(slot: Int, wordsPerRow: Int, numVecs: Int, bits: Int) -> Sign4PackSlot {
        var indices: [Int32] = []
        var rShifts: [UInt32] = []
        var lShifts: [UInt32] = []
        var masks: [UInt32] = []
        indices.reserveCapacity(wordsPerRow)
        rShifts.reserveCapacity(wordsPerRow)
        lShifts.reserveCapacity(wordsPerRow)
        masks.reserveCapacity(wordsPerRow)
        var hasActive = false
        for word in 0 ..< wordsPerRow {
            let bitBase = word * 32
            let vec = (bitBase / bits) + slot
            let vecBit = vec * bits
            if vec < numVecs, vecBit < bitBase + 32 {
                let rel = vecBit - bitBase
                indices.append(Int32(vec))
                rShifts.append(rel < 0 ? UInt32(-rel) : 0)
                lShifts.append(rel > 0 ? UInt32(rel) : 0)
                masks.append(0xFFFF_FFFF)
                hasActive = true
            } else {
                indices.append(0)
                rShifts.append(0)
                lShifts.append(0)
                masks.append(0)
            }
        }
        return Sign4PackSlot(indices: indices, rShifts: rShifts, lShifts: lShifts, masks: masks, hasActive: hasActive)
    }

    static func packSign4Unchecked(
        _ codeWords: MLXArray,
        wordsPerRow: Int,
        layout: MACaQVQLayout
    ) -> MLXArray {
        let bits = layout.bitsPerCodeWord
        let wordMask = UInt32((1 << bits) - 1)
        let masked = codeWords.asType(.uint32) & wordMask
        let numVecs = codeWords.dim(-1)
        let axis = masked.ndim - 1
        var acc: MLXArray?
        for slot in 0 ..< 4 {
            let spec = makePackSlot(slot: slot, wordsPerRow: wordsPerRow, numVecs: numVecs, bits: bits)
            guard spec.hasActive else { continue }
            let gathered = masked.take(MLXArray(spec.indices), axis: axis)
            let part = ((gathered >> MLXArray(spec.rShifts)) << MLXArray(spec.lShifts)) & MLXArray(spec.masks)
            acc = acc.map { $0 | part } ?? part
        }
        return (acc ?? MLXArray.zeros(Array(codeWords.shape.dropLast()) + [wordsPerRow], dtype: .uint32))
            .asType(.uint32)
    }

    static func unpackSign4Unchecked(
        _ packed: MLXArray,
        numVecs: Int,
        layout: MACaQVQLayout
    ) -> (indices: MLXArray, signs: MLXArray) {
        let bits = layout.bitsPerCodeWord
        let magBits = layout.magnitudeBits
        let codeMask = UInt32((1 << bits) - 1)
        let magMask = UInt32((1 << magBits) - 1)
        var loIdx: [Int32] = []
        var loShift: [UInt32] = []
        var hiIdx: [Int32] = []
        var hiShift: [UInt32] = []
        var hiMask: [UInt32] = []
        loIdx.reserveCapacity(numVecs)
        loShift.reserveCapacity(numVecs)
        hiIdx.reserveCapacity(numVecs)
        hiShift.reserveCapacity(numVecs)
        hiMask.reserveCapacity(numVecs)
        for vec in 0 ..< numVecs {
            let bitPos = vec * bits
            let wordIdx = bitPos >> 5
            let shift = bitPos & 31
            let crosses = shift + bits > 32
            loIdx.append(Int32(wordIdx))
            loShift.append(UInt32(shift))
            hiIdx.append(Int32(crosses ? wordIdx + 1 : wordIdx))
            hiShift.append(UInt32(crosses ? 32 - shift : 0))
            hiMask.append(crosses ? 0xFFFF_FFFF : 0)
        }
        let axis = packed.ndim - 1
        let loPart = packed.take(MLXArray(loIdx), axis: axis) >> MLXArray(loShift)
        let hiPart = (packed.take(MLXArray(hiIdx), axis: axis) << MLXArray(hiShift)) & MLXArray(hiMask)
        let rawCode = (loPart | hiPart) & codeMask
        let indices = (rawCode & magMask).asType(.uint16)
        let signShifts = MLXArray((0 ..< 4).map { UInt32(magBits + $0) })
        let signBits = (rawCode.expandedDimensions(axis: -1) >> signShifts) & UInt32(1)
        let signs = Float(1) - (Float(2) * signBits.asType(.float32))
        return (indices, signs)
    }
}

private extension MACaQSignFactoredVQ {
    static func normalizeGroups(
        _ weight: MLXArray,
        groupSize: Int,
        vectorDim: Int
    ) -> (normalized: MLXArray, scales: MLXArray) {
        let rawGroups = weight.asType(.float32).reshaped(-1, groupSize)
        let groups = which(isFinite(rawGroups), rawGroups, MLXArray(Float(0)))
        let rms = sqrt(mean(groups * groups, axis: -1, keepDims: true))
        let rawScale = maximum(rms, MLXArray(Float(1e-6)))
        let scales = minimum(rawScale, Float(Float16.greatestFiniteMagnitude)).asType(.bfloat16)
        let scaleF = scales.asType(.float32)
        let safeScale = which(scaleF .> Float(1e-12), scaleF, Float(1))
        let normalized = (groups / safeScale).reshaped(-1, vectorDim)
        return (normalized, scales)
    }

    static func dequantizeSign4Unchecked(
        codes: MLXArray,
        scales: MLXArray,
        codebook: MLXArray,
        groupSize: Int,
        layout: MACaQVQLayout,
        dtype: DType
    ) -> MLXArray {
        let leading = Array(codes.shape.dropLast())
        let groups = scales.dim(-1)
        let columns = groups * groupSize
        let numVecs = columns / layout.vectorDim
        let (indices, signs) = unpackSign4Unchecked(codes, numVecs: numVecs, layout: layout)
        let cb = codebook.asType(.float32)
        let idx = indices.asType(.int32)
        let gathered: MLXArray
        if cb.ndim == 3 {
            let experts = codes.dim(0)
            let cbSize = cb.dim(1)
            let offsets = (MLXArray(0 ..< experts).asType(.int32) * Int32(cbSize)).reshaped(experts, 1, 1)
            gathered = cb.reshaped(experts * cbSize, layout.vectorDim).take(idx + offsets, axis: 0)
        } else {
            gathered = cb.take(idx, axis: 0)
        }
        let signedVecs = gathered * signs
        let restored = signedVecs.reshaped(leading + [groups, groupSize])
            * scales.asType(.float32).expandedDimensions(axis: -1)
        return restored.reshaped(leading + [columns]).asType(dtype)
    }

    static func quantizeSign4Unchecked(
        _ weight: MLXArray,
        codebook: MLXArray,
        groupSize: Int,
        wordsPerRow: Int,
        layout: MACaQVQLayout
    ) -> (codes: MLXArray, scales: MLXArray) {
        let leading = Array(weight.shape.dropLast())
        let columns = weight.dim(-1)
        let numVecs = columns / layout.vectorDim
        let (normalized, scales) = normalizeGroups(weight, groupSize: groupSize, vectorDim: layout.vectorDim)
        let signBits = (normalized .< Float(0)).asType(.uint32)
        let magnitudes = MLX.abs(normalized)
        let indices = assignUnsignedIndices(
            magnitudes, codebook: codebook,
            experts: codebook.ndim == 3 ? weight.dim(0) : 0, vectorDim: layout.vectorDim)
        let magBits = layout.magnitudeBits
        let s0 = signBits[0..., 0] << UInt32(magBits)
        let s1 = signBits[0..., 1] << UInt32(magBits + 1)
        let s2 = signBits[0..., 2] << UInt32(magBits + 2)
        let s3 = signBits[0..., 3] << UInt32(magBits + 3)
        let codeWords = (indices.asType(.uint32) | s0 | s1 | s2 | s3).reshaped(leading + [numVecs])
        let packed = packSign4Unchecked(codeWords, wordsPerRow: wordsPerRow, layout: layout)
        return (packed, scales.reshaped(leading + [columns / groupSize]))
    }

    static func assignUnsignedIndices(
        _ magnitudes: MLXArray,
        codebook: MLXArray,
        experts: Int,
        vectorDim: Int
    ) -> MLXArray {
        guard experts > 0 else {
            return VectorCodebookMetal.assignNearestVectors(magnitudes, codebook: codebook)
        }
        let perExpert = magnitudes.reshaped(experts, -1, vectorDim)
        var chunks: [MLXArray] = []
        chunks.reserveCapacity(experts)
        for expert in 0 ..< experts {
            chunks.append(VectorCodebookMetal.assignNearestVectors(perExpert[expert], codebook: codebook[expert]))
        }
        return chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: 0)
    }

    static func fitUnsignedCodebookUnchecked(
        _ weight: MLXArray,
        groupSize: Int,
        targetK: Int,
        vectorDim: Int,
        maxSamples: Int,
        seed: UInt64
    ) -> MLXArray {
        let (normalized, _) = normalizeGroups(weight, groupSize: groupSize, vectorDim: vectorDim)
        let folded = MLX.abs(normalized)
        let clean = which(isFinite(folded), folded, MLXArray(Float(0)))
        let total = clean.dim(0)
        guard total > 0 else {
            return MLXArray.zeros([targetK, vectorDim], dtype: .bfloat16)
        }
        if total <= targetK {
            let padded = total < targetK
                ? concatenated([clean, MLXArray.zeros([targetK - total, vectorDim], dtype: .float32)], axis: 0)
                : clean
            let clamped = maximum(padded, MLXArray(Float(0)))
            eval(clamped)
            return clamped.asType(.bfloat16)
        }
        let sampleCap = max(targetK, maxSamples)
        let samples: MLXArray
        if total > sampleCap {
            var rng = SplitMix64(seed: seed)
            let picks = EMeansCore.sampleUniqueIndices(count: total, k: sampleCap, rng: &rng)
            samples = clean.take(MLXArray(picks), axis: 0)
        } else {
            samples = clean
        }
        eval(samples)
        var config = EMeansConfig(clusters: targetK, epochs: 2.5, finalizer: .lastEpochMean, seed: seed)
        if samples.dim(0) < targetK * 2 {
            config.revivalInterval = 0
        }
        let rawCentroids: MLXArray
        if let result = try? EMeans.fit(samples, config: config) {
            rawCentroids = result.centroids.asType(.float32)
        } else {
            var rng = SplitMix64(seed: seed)
            let picks = EMeansCore.sampleUniqueIndices(count: total, k: targetK, rng: &rng)
            rawCentroids = clean.take(MLXArray(picks), axis: 0)
        }
        let finite = which(isFinite(rawCentroids), rawCentroids, MLXArray(Float(0)))
        let nonNegative = maximum(finite, MLXArray(Float(0)))
        eval(nonNegative)
        return nonNegative.asType(.bfloat16)
    }
}
