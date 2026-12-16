import BasaltCore
import Foundation
import MLX

private struct AttentionCPUData {
    let qCodes: [Int8]
    let qScales: [Float]
    let kCodes: [Int8]
    let kScales: [Float]
    let vCodes: [UInt8]
    let vScales: [Float]
    let layout: UzuKVLayoutShape
    let gqa: Int
    let groupedRows: Int
    let log2Scale: Float
    let selectedBlocks: [Int32]?
    let blocksPerQuery: Int
    let compressionRatio: Int

    init(inputs: UzuSplitKVAttentionInputs, params: UzuAttentionParams, compressionRatio: Int = 1) {
        self.qCodes = inputs.qCodes.asArray(Int8.self)
        self.qScales = inputs.qScales.asType(.float32).asArray(Float.self)
        self.kCodes = inputs.kCodes.asArray(Int8.self)
        self.kScales = inputs.kScales.asType(.float32).asArray(Float.self)
        self.vCodes = inputs.vCodes.asArray(UInt8.self)
        self.vScales = inputs.vScales.asType(.float32).asArray(Float.self)
        self.layout = UzuKVLayoutShape(headDim: params.headDim, numKVHeads: params.numKVHeads, layout: .rowMajor)
        self.gqa = params.numQHeads / max(1, params.numKVHeads)
        self.groupedRows = self.gqa * params.qLen
        self.log2Scale = params.scale * Float(1.4426950408889634)
        self.selectedBlocks = inputs.selectedBlocks?.asType(.int32).asArray(Int32.self)
        self.blocksPerQuery = max(0, inputs.blocksPerQuery)
        self.compressionRatio = max(1, compressionRatio)
    }

    func sparseKeys(qPos: Int, params: UzuAttentionParams) -> [Int] {
        guard let selectedBlocks else { return [] }
        let spTokens = params.qOffset + qPos + 1
        let contigBlocks = spTokens / compressionRatio
        let partialCount = spTokens % compressionRatio
        var keys: [Int] = []
        keys.reserveCapacity(blocksPerQuery * compressionRatio + partialCount)
        for b in 0 ..< blocksPerQuery {
            let blk = Int(selectedBlocks[qPos * blocksPerQuery + b])
            if blk >= 0, blk < contigBlocks {
                for off in 0 ..< compressionRatio {
                    let slot = blk * compressionRatio + off
                    if slot < params.kLen { keys.append(slot) }
                }
            }
        }
        for off in 0 ..< partialCount {
            let slot = contigBlocks * compressionRatio + off
            if slot < params.kLen { keys.append(slot) }
        }
        return keys
    }
}

extension UzuSplitKVAttentionKernel {
    static func attendFallback(
        inputs: UzuSplitKVAttentionInputs,
        params: UzuAttentionParams,
        compressionRatio: Int = 1
    ) -> MLXArray {
        let splits = 1
        let partials = vectorSplitFallback(
            inputs: inputs, params: params, numSplits: splits, compressionRatio: compressionRatio
        )
        let gqa = params.numQHeads / max(1, params.numKVHeads)
        return combineSplitsFallback(
            partials: partials,
            params: params,
            paddedRows: gqa * params.qLen,
            gate: inputs.gate,
            sinks: inputs.sinks,
            outputDType: inputs.outputDType
        )
    }

    static func vectorSplitFallback(
        inputs: UzuSplitKVAttentionInputs,
        params: UzuAttentionParams,
        numSplits: Int,
        compressionRatio: Int = 1
    ) -> UzuSplitKVPartials {
        let data = AttentionCPUData(inputs: inputs, params: params, compressionRatio: compressionRatio)
        let totalRows = params.numKVHeads * data.groupedRows
        var values = [Float](repeating: 0, count: numSplits * totalRows * params.headDim)
        var maxs = [Float](repeating: -Float.infinity, count: numSplits * totalRows)
        var sums = [Float](repeating: 0, count: numSplits * totalRows)
        for sp in 0 ..< numSplits {
            let kStart = sp * params.kLen / numSplits
            let kEnd = (sp + 1) * params.kLen / numSplits
            for kvh in 0 ..< params.numKVHeads {
                for gr in 0 ..< data.groupedRows {
                    let acc = accumulateSplitRowCPU(
                        data: data, params: params, kvHead: kvh, groupedRow: gr, kRange: kStart ..< kEnd
                    )
                    let rowIdx = (sp * params.numKVHeads + kvh) * data.groupedRows + gr
                    maxs[rowIdx] = acc.rowMax
                    sums[rowIdx] = acc.rowSum
                    for c in 0 ..< params.headDim { values[rowIdx * params.headDim + c] = acc.rotated[c] }
                }
            }
        }
        return UzuSplitKVPartials(
            values: MLXArray(values, [numSplits, params.numKVHeads, data.groupedRows, params.headDim]).asType(.bfloat16),
            maxs: MLXArray(maxs, [numSplits, params.numKVHeads, data.groupedRows]),
            sums: MLXArray(sums, [numSplits, params.numKVHeads, data.groupedRows])
        )
    }

    private static func accumulateSplitRowCPU(
        data: AttentionCPUData,
        params: UzuAttentionParams,
        kvHead: Int,
        groupedRow: Int,
        kRange: Range<Int>
    ) -> (rotated: [Float], rowMax: Float, rowSum: Float) {
        let qPos = groupedRow % params.qLen
        let qIdx = kvHead * data.groupedRows + groupedRow
        let qScale = data.qScales[qIdx] * data.log2Scale
        var rowMax = -Float.infinity
        var rowSum: Float = 0
        var acc = [Float](repeating: 0, count: params.headDim)
        let win = params.slidingWindowSize ?? Int.max
        let ring = params.ringOffset ?? 0
        let keys = data.selectedBlocks != nil
            ? (kRange.lowerBound == 0 ? data.sparseKeys(qPos: qPos, params: params) : [])
            : Array(kRange)
        for key in keys {
            if data.selectedBlocks == nil {
                let keyPos = keyPositionCPU(key: key, kLen: params.kLen, prefixLen: params.qOffset, ringOffset: ring)
                guard isKeyVisibleCPU(qPos: qPos, keyPos: keyPos, prefixLen: params.qOffset, isCausal: params.isCausal, window: win) else {
                    continue
                }
            }
            let scIdx = data.layout.scaleIndex(key: key, kvHead: kvHead)
            let dot = dotQKCPU(data: data, qIdx: qIdx, key: key, kvHead: kvHead, headDim: params.headDim)
            let score = dot * qScale * data.kScales[scIdx]
            let nextMax = max(rowMax, score)
            let alpha = rowSum > 0 ? exp2(rowMax - nextMax) : 0
            let prob = exp2(score - nextMax)
            rowSum = rowSum * alpha + prob
            rowMax = nextMax
            let weight = prob * data.vScales[scIdx]
            for c in 0 ..< params.headDim {
                let vVal = Float(Int(data.vCodes[data.layout.vCodeIndex(key: key, kvHead: kvHead, channel: c)]) - 128)
                acc[c] = acc[c] * alpha + weight * vVal
            }
        }
        return (acc, rowMax, rowSum)
    }

    private static func dotQKCPU(
        data: AttentionCPUData,
        qIdx: Int,
        key: Int,
        kvHead: Int,
        headDim: Int
    ) -> Float {
        var sum: Float = 0
        for c in 0 ..< headDim {
            let qv = Float(data.qCodes[qIdx * headDim + c])
            let kv = Float(data.kCodes[data.layout.kCodeIndex(key: key, kvHead: kvHead, channel: c)])
            sum += qv * kv
        }
        return sum
    }

    private static func keyPositionCPU(key: Int, kLen: Int, prefixLen: Int, ringOffset: Int) -> Int {
        guard key < kLen else { return Int.max }
        if key >= prefixLen { return key }
        return key >= ringOffset ? (key - ringOffset) : (key + prefixLen - ringOffset)
    }

    private static func isKeyVisibleCPU(
        qPos: Int,
        keyPos: Int,
        prefixLen: Int,
        isCausal: Bool,
        window: Int
    ) -> Bool {
        guard keyPos < Int.max else { return false }
        let logicalQ = prefixLen + qPos
        if isCausal && keyPos > logicalQ { return false }
        if window < Int.max {
            let behind = isCausal ? (window - 1) : (window / 2)
            let ahead = isCausal ? 0 : (window / 2)
            if keyPos < logicalQ - behind || keyPos > logicalQ + ahead { return false }
        }
        return true
    }
}

extension UzuSplitKVAttentionKernel {
    static func combineSplitsFallback(
        partials: UzuSplitKVPartials,
        params: UzuAttentionParams,
        paddedRows: Int,
        gate: MLXArray?,
        sinks: MLXArray?,
        outputDType: DType
    ) -> MLXArray {
        let numSplits = partials.values.dim(0)
        let gqa = params.numQHeads / max(1, params.numKVHeads)
        let groupedRows = gqa * params.qLen
        let pVals = partials.values.asType(.float32).asArray(Float.self)
        let pMaxs = partials.maxs.asType(.float32).asArray(Float.self)
        let pSums = partials.sums.asType(.float32).asArray(Float.self)
        let sinkArr = sinks?.asType(.float32).asArray(Float.self)
        let splitRows = params.numKVHeads * paddedRows
        var combined = [Float](repeating: 0, count: params.numKVHeads * groupedRows * params.headDim)
        var outMax = [Float](repeating: -Float.infinity, count: params.numKVHeads * groupedRows)
        var outSum = [Float](repeating: 0, count: params.numKVHeads * groupedRows)
        for kvh in 0 ..< params.numKVHeads {
            for gr in 0 ..< groupedRows {
                let qHead = kvh * gqa + (gr / params.qLen)
                let srcRow = kvh * paddedRows + gr
                var gMax = sinkArr.map { $0[qHead] * Float(1.4426950408889634) } ?? -Float.infinity
                for sp in 0 ..< numSplits where pSums[sp * splitRows + srcRow] > 0 {
                    gMax = max(gMax, pMaxs[sp * splitRows + srcRow])
                }
                var denom: Float = 0
                let dstBase = (kvh * groupedRows + gr) * params.headDim
                for sp in 0 ..< numSplits where pSums[sp * splitRows + srcRow] > 0 {
                    let w = exp2(pMaxs[sp * splitRows + srcRow] - gMax)
                    denom += w * pSums[sp * splitRows + srcRow]
                    let valBase = (sp * splitRows + srcRow) * params.headDim
                    for c in 0 ..< params.headDim { combined[dstBase + c] += w * pVals[valBase + c] }
                }
                outMax[kvh * groupedRows + gr] = gMax
                outSum[kvh * groupedRows + gr] = denom
            }
        }
        let rotInputs = UzuRotatedOutputInputs(
            rotatedValues: MLXArray(combined, [params.numKVHeads, groupedRows, params.headDim]),
            rowMaxs: MLXArray(outMax, [params.numKVHeads, groupedRows]),
            denominators: MLXArray(outSum, [params.numKVHeads, groupedRows]),
            gate: gate,
            sinks: sinks
        )
        return applyRotatedOutputFallback(inputs: rotInputs, params: params, outputDType: outputDType)
    }

    static func applyRotatedOutputFallback(
        inputs: UzuRotatedOutputInputs,
        params: UzuAttentionParams,
        outputDType: DType
    ) -> MLXArray {
        let gqa = params.numQHeads / max(1, params.numKVHeads)
        let groupedRows = gqa * params.qLen
        let rotFlat = inputs.rotatedValues.asType(.float32).asArray(Float.self)
        let maxFlat = inputs.rowMaxs.asType(.float32).asArray(Float.self)
        let denFlat = inputs.denominators.asType(.float32).asArray(Float.self)
        let sinkArr = inputs.sinks?.asType(.float32).asArray(Float.self)
        let gateArr = inputs.gate?.asType(.float32).asArray(Float.self)
        let (oStrideH, oStrideQ) = outputStrides(for: params)
        let gateStride = params.gateRowStride ?? (params.numQHeads * params.headDim)
        var out = [Float](repeating: 0, count: params.qLen * params.numQHeads * params.headDim)
        for kvh in 0 ..< params.numKVHeads {
            for gr in 0 ..< groupedRows {
                let rowIdx = kvh * groupedRows + gr
                let headInGroup = gr / params.qLen
                let qPos = gr - headInGroup * params.qLen
                let qHead = kvh * gqa + headInGroup
                let sinkTerm = (sinkArr != nil && maxFlat[rowIdx].isFinite)
                    ? exp2(sinkArr![qHead] * Float(1.4426950408889634) - maxFlat[rowIdx]) : 0
                let invDen = denFlat[rowIdx] > 0 ? (1.0 / (denFlat[rowIdx] + sinkTerm)) : 0
                let slice = (0 ..< params.headDim).map { rotFlat[rowIdx * params.headDim + $0] * invDen }
                let h = (params.headDim > 0 && (params.headDim & (params.headDim - 1)) == 0)
                    ? UzuAttentionPrepareKernel.walshHadamardCPU(slice) : slice
                let outBase = qHead * oStrideH + qPos * oStrideQ
                let gateBase = qPos * gateStride + qHead * params.headDim
                for c in 0 ..< params.headDim {
                    var val = h[c] * UzuKVLayoutShape.rotationSign(channel: c)
                    if let gArr = gateArr { val *= 1.0 / (1.0 + exp(-gArr[gateBase + c])) }
                    out[outBase + c] = val
                }
            }
        }
        return MLXArray(out, outputShape(for: params)).asType(outputDType)
    }

    static func blockScoreFallback(
        inputs: UzuBlockScoreInputs,
        config: UzuBlockScoreConfig
    ) -> MLXArray {
        let qC = inputs.queryCodes.asArray(Int8.self)
        let qS = inputs.queryScales.asType(.float32).asArray(Float.self)
        let kC = inputs.keyCodes.asArray(Int8.self)
        let kS = inputs.keyScales.asType(.float32).asArray(Float.self)
        let cachedBlocks = config.prefixTokens / config.compressionRatio
        var out = [Float](repeating: -Float.infinity, count: config.rowCount * config.candidateBlocks)
        for q in 0 ..< config.rowCount {
            let maxVis = (config.prefixTokens + config.firstRow + q + 1) / config.compressionRatio
            for b in 0 ..< config.candidateBlocks {
                let slot = b < cachedBlocks
                    ? (config.cachedBlockRow + b)
                    : ((b + 1) * config.compressionRatio - 1 - config.prefixTokens)
                guard b < maxVis, slot < inputs.keyCodes.dim(0) else { continue }
                var headSum: Float = 0
                for h in 0 ..< config.numHeads {
                    var dot: Float = 0
                    let qOff = (h * config.queryRows + config.firstRow + q) * config.headDim
                    let kOff = slot * config.headDim
                    for c in 0 ..< config.headDim { dot += Float(qC[qOff + c]) * Float(kC[kOff + c]) }
                    headSum += qS[h * config.queryRows + config.firstRow + q] * max(dot, 0)
                }
                out[q * config.candidateBlocks + b] = headSum * kS[slot]
            }
        }
        return MLXArray(out, [config.rowCount, config.candidateBlocks]).asType(config.outputDType)
    }
}
