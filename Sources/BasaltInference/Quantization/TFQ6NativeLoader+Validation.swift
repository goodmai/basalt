import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension TFQ6NativeLoader {
    package static func buildLinear(from shard: TFQ6ParsedShard, metaIndex: Int, bias: MLXArray? = nil) throws -> TFQ6Linear {
        let meta = shard.metas[metaIndex]
        try validateMetaSliceBounds(meta, shard: shard)
        let (rows, cols) = (Int(meta.rows), Int(meta.cols))
        let (nbr, nbc) = (rows / 128, cols / 128)
        let words = MLXArray(Array(shard.words[Int(meta.wordOff) ..< (Int(meta.wordOff) + Int(meta.wordCount))]))
        let scales = MLXArray(Array(shard.scales[Int(meta.scOff) ..< (Int(meta.scOff) + nbr * nbc)])).view(dtype: .float16)
        let (rbRates, rbWOffs) = try buildRowBlockArrays(shard: shard, meta: meta, metaIndex: metaIndex)
        let su = meta.hasSU ? MLXArray(Array(shard.suSv[Int(meta.suOff) ..< (Int(meta.suOff) + cols)])).view(dtype: .float16) : nil
        let sv = meta.hasSV ? MLXArray(Array(shard.suSv[Int(meta.svOff) ..< (Int(meta.svOff) + rows)])).view(dtype: .float16) : nil
        let params = TFQ6LayerParams(
            padded: .init(rows, cols), orig: .init(meta.effectiveOrigRows, meta.effectiveOrigCols),
            fixedRateX2: meta.isMixed ? 0 : Int(meta.rateX2), flags: .init(hasSU: meta.hasSU, hasSV: meta.hasSV, useA8: meta.hasA8)
        )
        return TFQ6Linear(buffers: TFQ6DenseBuffers(words: words, scales: scales, rbRates: rbRates, rbWOffs: rbWOffs, equilibration: .init(su: su, sv: sv), params: params), bias: bias)
    }

    private static func buildRowBlockArrays(shard: TFQ6ParsedShard, meta: TFQ6TensorMeta, metaIndex: Int) throws -> (MLXArray, MLXArray) {
        let (nbr, nbc) = (Int(meta.rows) / 128, Int(meta.cols) / 128)
        if meta.isMixed {
            guard let rb = shard.rowBlockMetas[metaIndex], rb.rates.count == nbr, rb.wordOffs.count == nbr + 1 else {
                throw BasaltError.modelConfigurationInvalid(path: meta.name, reason: "missing or invalid TFQ6 row-block metadata")
            }
            return (MLXArray(rb.rates), MLXArray(Array(rb.wordOffs.dropLast())))
        }
        let r = Int(meta.rateX2)
        let rowWords = UInt64(nbc * 256 * r)
        return (MLXArray([UInt8](repeating: UInt8(r), count: nbr)), MLXArray((0 ..< nbr).map { UInt64($0) * rowWords }))
    }

    static func buildSwitchLinear(
        from experts: [Int: (TFQ6ParsedShard, Int)], target: SwitchLinear, path: String
    ) throws -> TFQ6SwitchLinear {
        let (count, m0) = try validateSwitchTarget(experts: experts, target: target, path: path)
        let buffers = try packSwitchBuffers(experts: experts, count: count, ref: m0, path: path)
        return TFQ6SwitchLinear(buffers: buffers, expertCount: count)
    }

    private static func validateSwitchTarget(
        experts: [Int: (TFQ6ParsedShard, Int)], target: SwitchLinear, path: String
    ) throws -> (Int, TFQ6TensorMeta) {
        guard case .value(let targetWeight)? = target.parameters()["weight"], targetWeight.shape.count == 3 else {
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "expected 3D SwitchLinear weight parameter")
        }
        let (count, expectedOut, expectedIn) = (targetWeight.shape[0], targetWeight.shape[1], targetWeight.shape[2])
        guard count > 0, experts.count == count, let (firstShard, firstIdx) = experts[0] else {
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "TFQ6 MoE expert count \(experts.count) != expected \(count) or missing expert 0")
        }
        let m0 = firstShard.metas[firstIdx]
        guard !m0.isMixed, m0.rows > 0, m0.cols > 0, m0.rows.isMultiple(of: 128), m0.cols.isMultiple(of: 128) else {
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "TFQ6 MoE requires uniform non-mixed 128-aligned experts")
        }
        guard m0.effectiveOrigRows == expectedOut, m0.effectiveOrigCols == expectedIn else {
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "TFQ6 MoE shape \(m0.effectiveOrigRows)x\(m0.effectiveOrigCols) != \(expectedOut)x\(expectedIn)")
        }
        return (count, m0)
    }

    private static func packSwitchBuffers(
        experts: [Int: (TFQ6ParsedShard, Int)], count: Int, ref m0: TFQ6TensorMeta, path: String
    ) throws -> TFQ6SwitchBuffers {
        let (rows, cols, r2) = (Int(m0.rows), Int(m0.cols), Int(m0.rateX2))
        let (nbr, nbc) = (rows / 128, cols / 128)
        let (wPer, sPer) = (Int(m0.wordCount), nbr * nbc)
        for e in 0 ..< count {
            guard let (sh, idx) = experts[e] else {
                throw BasaltError.modelConfigurationInvalid(path: path, reason: "TFQ6 MoE missing contiguous expert \(e)")
            }
            try validateExpertConsistency(sh.metas[idx], ref: m0, shard: sh, path: path, expert: e)
        }
        let (totalW, ovW) = count.multipliedReportingOverflow(by: wPer)
        let (totalS, ovS) = count.multipliedReportingOverflow(by: sPer)
        let (totalSU, ovSU) = count.multipliedReportingOverflow(by: cols)
        let (totalSV, ovSV) = count.multipliedReportingOverflow(by: rows)
        guard !ovW, !ovS, !ovSU, !ovSV else {
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "TFQ6 MoE buffer size overflow")
        }
        var allWords = [UInt32](repeating: 0, count: totalW)
        var allScales = [UInt16](repeating: 0, count: totalS)
        var allSU: [UInt16]? = m0.hasSU ? [UInt16](repeating: 0x3C00, count: totalSU) : nil
        var allSV: [UInt16]? = m0.hasSV ? [UInt16](repeating: 0x3C00, count: totalSV) : nil
        for e in 0 ..< count {
            guard let (sh, idx) = experts[e] else { continue }
            let m = sh.metas[idx]
            allWords.replaceSubrange((e * wPer) ..< ((e + 1) * wPer), with: sh.words[Int(m.wordOff) ..< (Int(m.wordOff) + wPer)])
            allScales.replaceSubrange((e * sPer) ..< ((e + 1) * sPer), with: sh.scales[Int(m.scOff) ..< (Int(m.scOff) + sPer)])
            if m.hasSU { allSU?.replaceSubrange((e * cols) ..< ((e + 1) * cols), with: sh.suSv[Int(m.suOff) ..< (Int(m.suOff) + cols)]) }
            if m.hasSV { allSV?.replaceSubrange((e * rows) ..< ((e + 1) * rows), with: sh.suSv[Int(m.svOff) ..< (Int(m.svOff) + rows)]) }
        }
        let params = TFQ6LayerParams(
            padded: .init(rows, cols), orig: .init(m0.effectiveOrigRows, m0.effectiveOrigCols),
            fixedRateX2: r2, flags: .init(hasSU: allSU != nil, hasSV: allSV != nil, useA8: m0.hasA8)
        )
        return TFQ6SwitchBuffers(
            words: MLXArray(allWords), scales: MLXArray(allScales).view(dtype: .float16),
            rates: MLXArray([UInt8](repeating: UInt8(r2), count: count * nbr)),
            su: allSU.map { MLXArray($0).view(dtype: .float16) },
            sv: allSV.map { MLXArray($0).view(dtype: .float16) }, params: params
        )
    }
}
