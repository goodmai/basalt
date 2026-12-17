import Foundation
import MLX

extension UzuEmbeddingPoolingKernel {
    static func validateLookupTable(_ table: UzuEmbeddingTable, outHint: DType?) -> NormalizedLookupMeta? {
        switch table {
        case .dense(let weights):
            guard weights.ndim == 2, weights.dim(0) > 0, weights.dim(1) > 0,
                  supportedDTypes.contains(weights.dtype)
            else { return nil }
            let dtype = outHint ?? weights.dtype
            return NormalizedLookupMeta(
                vocabSize: weights.dim(0), modelDim: weights.dim(1), outDType: dtype,
                tableKind: 0, quantBits: 8, quantSigned: 0, quantMethod: 0, groupSize: 1,
                values: weights, scales: MLXArray.zeros([1], dtype: dtype),
                biases: MLXArray.zeros([1], dtype: dtype), zeroPoints: MLXArray.zeros([1], dtype: .uint8)
            )
        case .quantized(let weights, let scales, let biases, let zeroPoints, let spec):
            guard weights.ndim == 2, scales.ndim == 2,
                  weights.dtype == .uint8, supportedDTypes.contains(scales.dtype),
                  spec.groupSize > 0, [2, 4, 8].contains(spec.bits),
                  !(spec.signed && spec.bits != 8)
            else { return nil }
            let vocab = weights.dim(0)
            guard vocab > 0, scales.dim(0) == vocab, scales.dim(1) > 0 else { return nil }
            let valuesPerByte = 8 / spec.bits
            let modelDim = weights.dim(1) * valuesPerByte
            let numGroups = (modelDim + spec.groupSize - 1) / spec.groupSize
            guard scales.dim(1) == numGroups else { return nil }
            if spec.method == .scaleBias {
                guard let biases, biases.shape == scales.shape, biases.dtype == scales.dtype else { return nil }
            } else if spec.method == .scaleZeroPoint {
                guard let zeroPoints, zeroPoints.ndim == 2, zeroPoints.dtype == .uint8,
                      zeroPoints.dim(0) == vocab, zeroPoints.dim(1) == (numGroups + valuesPerByte - 1) / valuesPerByte
                else { return nil }
            }
            let dtype = outHint ?? scales.dtype
            return NormalizedLookupMeta(
                vocabSize: vocab, modelDim: modelDim, outDType: dtype,
                tableKind: 1, quantBits: spec.bits, quantSigned: spec.signed ? 1 : 0,
                quantMethod: spec.method.rawValue, groupSize: spec.groupSize,
                values: weights, scales: scales,
                biases: biases ?? MLXArray.zeros([1], dtype: dtype),
                zeroPoints: zeroPoints ?? MLXArray.zeros([1], dtype: .uint8)
            )
        }
    }

    public static func referenceLookupEmbedding(
        tokenIDs: MLXArray,
        table: UzuEmbeddingTable,
        hadamardFactors: MLXArray? = nil,
        config: UzuEmbeddingLookupConfig = UzuEmbeddingLookupConfig()
    ) -> MLXArray {
        let denseTable = materializeDenseTable(table)
        let vocabSize = denseTable.dim(0), modelDim = denseTable.dim(1)
        let flatIDs = tokenIDs.reshaped(tokenIDs.size).asType(.int32).asArray(Int32.self)
        let rowPosArr = config.rowPositions?.asType(.int32).asArray(Int32.self)
        let tableVals = denseTable.asType(.float32).asArray(Float.self)
        var outVals = [Float](repeating: 0, count: flatIDs.count * modelDim)
        for (b, rawID) in flatIDs.enumerated() {
            var pos = Int(rawID)
            if let rowPosArr, pos >= 0, pos < rowPosArr.count {
                pos = Int(rowPosArr[pos])
            }
            let tok = pos - config.firstRow
            guard pos >= config.firstRow, tok >= 0, tok < vocabSize else { continue }
            let srcBase = tok * modelDim
            let dstBase = b * modelDim
            for d in 0 ..< modelDim {
                outVals[dstBase + d] = tableVals[srcBase + d] * config.inputScale
            }
        }
        var result = MLXArray(outVals, [flatIDs.count, modelDim])
        if case .quantized = table, config.hadamardSize != 0 {
            result = result.asType(denseTable.dtype).asType(.float32)
        }
        if config.hadamardSize != 0, let hadamardFactors {
            let transformed = UzuFusedNormLogitKernel.referenceHadamard(result, blockSize: config.hadamardSize)
            result = transformed * hadamardFactors.asType(.float32).reshaped(1, modelDim)
        }
        return result.asType(denseTable.dtype).reshaped(tokenIDs.shape + [modelDim])
    }

    private static func materializeDenseTable(_ table: UzuEmbeddingTable) -> MLXArray {
        switch table {
        case .dense(let weights):
            return weights
        case .quantized(let weights, let scales, let biases, let zeroPoints, let spec):
            let vocab = weights.dim(0), rowBytes = weights.dim(1), valuesPerByte = 8 / spec.bits
            let modelDim = rowBytes * valuesPerByte
            let numGroups = (modelDim + spec.groupSize - 1) / spec.groupSize
            let rawBytes = weights.asArray(UInt8.self)
            let scaleArr = scales.asType(.float32).asArray(Float.self)
            let biasArr = biases?.asType(.float32).asArray(Float.self)
            let zpBytes = zeroPoints?.asArray(UInt8.self)
            let zpRowBytes = (numGroups + valuesPerByte - 1) / valuesPerByte
            var decoded = [Float](repeating: 0, count: vocab * modelDim)
            let mask = (1 << spec.bits) - 1
            for r in 0 ..< vocab {
                for d in 0 ..< modelDim {
                    let byteVal = Int(rawBytes[r * rowBytes + d / valuesPerByte])
                    let rawCode = (byteVal >> (spec.bits * (d % valuesPerByte))) & mask
                    let code: Float = (spec.signed && spec.bits == 8) ? Float(Int8(bitPattern: UInt8(rawCode))) : Float(rawCode)
                    let g = d / spec.groupSize
                    let sc = scaleArr[r * numGroups + g]
                    let bi: Float
                    switch spec.method {
                    case .scaleBias: bi = biasArr?[r * numGroups + g] ?? 0
                    case .scaleZeroPoint:
                        let zb = Int(zpBytes?[r * zpRowBytes + g / valuesPerByte] ?? 0)
                        bi = -sc * Float((zb >> (spec.bits * (g % valuesPerByte))) & mask)
                    case .scaleSymmetric:
                        bi = -sc * (spec.bits == 2 ? 2.0 : (spec.bits == 4 ? 8.0 : 128.0))
                    }
                    decoded[r * modelDim + d] = sc * code + bi
                }
            }
            return MLXArray(decoded, [vocab, modelDim]).asType(scales.dtype)
        }
    }
}

extension UzuEmbeddingPoolingKernel {
    public static func referenceMapTokenIDs(_ ids: MLXArray, mapping: MLXArray, vocabSize: Int) -> MLXArray {
        let mapArr = mapping.asType(.int32).asArray(Int32.self)
        let mapped = ids.asType(.int32).asArray(Int32.self).map { id in
            let i = Int(id)
            return (i >= 0 && i < vocabSize) ? mapArr[i] : id
        }
        return MLXArray(mapped, ids.shape).asType(mapping.dtype)
    }

    public static func referenceGatherVocabularyLogits(
        packed: MLXArray,
        rowPositions: MLXArray,
        bias: MLXArray? = nil,
        biasIndexedByVocab: Bool? = nil
    ) -> MLXArray {
        let vocabSize = packed.dim(-1), columns = rowPositions.dim(0), batch = packed.size / vocabSize
        let packed2D = packed.reshaped(batch, vocabSize).asType(.float32)
        let posArr = rowPositions.asType(.int32).asArray(Int32.self)
        let byVocab = biasIndexedByVocab ?? (bias.map { $0.dim(0) != columns && $0.dim(0) == vocabSize } ?? false)
        let biasArr = bias?.asType(.float32).asArray(Float.self)
        let packedArr = packed2D.asArray(Float.self)
        var out = [Float](repeating: 0, count: batch * columns)
        for b in 0 ..< batch {
            for c in 0 ..< columns {
                let p = Int(posArr[c])
                guard p >= 0, p < vocabSize else { continue }
                let bVal = biasArr.map { byVocab ? $0[p] : $0[c] } ?? 0
                out[b * columns + c] = packedArr[b * vocabSize + p] + bVal
            }
        }
        return MLXArray(out, [batch, columns]).asType(packed.dtype).reshaped(Array(packed.shape.dropLast()) + [columns])
    }

    public static func referencePool(
        _ input: MLXArray,
        mode: UzuPoolingMode,
        attentionMask: MLXArray? = nil
    ) -> MLXArray {
        let is2D = input.ndim == 2
        let x3 = (is2D ? input.reshaped(1, input.dim(0), input.dim(1)) : input).asType(.float32)
        let batch = x3.dim(0), seqLen = x3.dim(1), hiddenDim = x3.dim(2)
        let mask2: MLXArray? = attentionMask.map { m in
            let reshaped = (is2D && m.ndim == 1) ? m.reshaped(1, m.dim(0)) : m
            return maximum(reshaped.asType(.float32), MLXArray(Float(0)))
        }
        let out3: MLXArray
        switch mode {
        case .mean:
            if let mask2 {
                let w = mask2.reshaped(batch, seqLen, 1)
                let wSum = sum(w, axis: 1)
                let valid = wSum .> Float(0)
                let denom = MLX.where(valid, wSum, MLXArray(Float(1)))
                let rawSum = sum(x3 * w, axis: 1)
                out3 = MLX.where(valid, rawSum / denom, MLXArray.zeros([batch, hiddenDim], dtype: .float32))
            } else {
                out3 = mean(x3, axis: 1)
            }
        case .last, .cls:
            let maskArr = mask2?.asArray(Float.self)
            var slices: [MLXArray] = []
            for b in 0 ..< batch {
                if let maskArr {
                    let row = (0 ..< seqLen).map { maskArr[b * seqLen + $0] }
                    let idx = mode == .last ? row.lastIndex(where: { $0 > 0 }) : row.firstIndex(where: { $0 > 0 })
                    slices.append(idx.map { x3[b, $0, 0...] } ?? MLXArray.zeros([hiddenDim], dtype: .float32))
                } else {
                    slices.append(x3[b, mode == .last ? (seqLen - 1) : 0, 0...])
                }
            }
            out3 = stacked(slices, axis: 0)
        }
        let typed = out3.asType(input.dtype)
        return is2D ? typed.reshaped(hiddenDim) : typed
    }
}
