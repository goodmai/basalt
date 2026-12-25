import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension TFQ6NativeLoader {
    package static func applyShards(_ shardURLs: [URL], to model: Module, directory: URL) throws {
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        var linearMap = [String: TFQ6Linear]()
        var moeBuckets = [String: [Int: (TFQ6ParsedShard, Int)]]()
        for url in shardURLs {
            let parsed = try TFQ6ParsedShard.parse(data: Data(contentsOf: url, options: .mappedIfSafe), verifyChecksums: true)
            if url.lastPathComponent.hasPrefix("moe_L"), let layerNum = parseMoELayerIndex(url.lastPathComponent) {
                let prefix = moeSwitchPrefix(in: named, layerNum: layerNum)
                for (metaIdx, meta) in parsed.metas.enumerated() {
                    if let (projName, expertIdx) = parseMoEExpertTensor(meta.name) {
                        moeBuckets["\(prefix).\(projName)", default: [:]][expertIdx] = (parsed, metaIdx)
                    } else if meta.name.hasPrefix("shared.") {
                        let proj = String(meta.name.dropFirst("shared.".count))
                        let resolved = resolveModulePath("model.layers.\(layerNum).mlp.shared_expert.\(proj)", in: named)
                            ?? resolveModulePath("model.layers.\(layerNum).mlp.shared_experts.\(proj)", in: named)
                        if let resolved, let existing = named[resolved] as? Linear {
                            linearMap[resolved] = buildLinear(from: parsed, metaIndex: metaIdx, bias: existing.bias)
                        }
                    }
                }
            } else {
                for metaIdx in 0 ..< parsed.metas.count {
                    guard let resolved = resolveModulePath(parsed.metas[metaIdx].name, in: named),
                          let existing = named[resolved] as? Linear else { continue }
                    linearMap[resolved] = buildLinear(from: parsed, metaIndex: metaIdx, bias: existing.bias)
                }
            }
        }
        var updates = [(String, Module)]()
        for (path, mod) in linearMap { updates.append((path, mod)) }
        for (path, experts) in moeBuckets where named[path] is SwitchLinear {
            if let sw = try buildSwitchLinear(from: experts) { updates.append((path, sw)) }
        }
        if !updates.isEmpty {
            model.update(modules: ModuleChildren.unflattened(updates))
            model.invalidateCompiledTraces()
        }
        _ = directory
    }

    package static func resolveModulePath(_ raw: String, in named: [String: Module]) -> String? {
        if named[raw] != nil { return raw }
        let alt = raw.hasPrefix("language_model.")
            ? String(raw.dropFirst("language_model.".count))
            : "language_model.\(raw)"
        return named[alt] != nil ? alt : nil
    }

    package static func buildLinear(from shard: TFQ6ParsedShard, metaIndex: Int, bias: MLXArray? = nil) -> TFQ6Linear {
        let meta = shard.metas[metaIndex]
        let (rows, cols) = (Int(meta.rows), Int(meta.cols))
        let (nbr, nbc) = (rows / 128, cols / 128)
        let wStart = Int(meta.wordOff)
        let words = MLXArray(Array(shard.words[wStart ..< (wStart + Int(meta.wordCount))]))
        let sStart = Int(meta.scOff)
        let scales = MLXArray(Array(shard.scales[sStart ..< (sStart + nbr * nbc)])).view(dtype: .float16)
        let (rbRates, rbWOffs): (MLXArray, MLXArray)
        if meta.isMixed, let rb = shard.rowBlockMetas[metaIndex] {
            rbRates = MLXArray(rb.rates)
            rbWOffs = MLXArray(Array(rb.wordOffs.dropLast()))
        } else {
            let r = Int(meta.rateX2)
            rbRates = MLXArray([UInt8](repeating: UInt8(r), count: nbr))
            let rowWords = UInt64(nbc * 256 * r)
            rbWOffs = MLXArray((0 ..< nbr).map { UInt64($0) * rowWords })
        }
        let su = meta.hasSU ? MLXArray(Array(shard.suSv[Int(meta.suOff) ..< (Int(meta.suOff) + cols)])).view(dtype: .float16) : nil
        let sv = meta.hasSV ? MLXArray(Array(shard.suSv[Int(meta.svOff) ..< (Int(meta.svOff) + rows)])).view(dtype: .float16) : nil
        let params = TFQ6LayerParams(
            padded: .init(rows, cols), orig: .init(meta.effectiveOrigRows, meta.effectiveOrigCols),
            fixedRateX2: meta.isMixed ? 0 : Int(meta.rateX2), flags: .init(hasSU: meta.hasSU, hasSV: meta.hasSV, useA8: meta.hasA8)
        )
        return TFQ6Linear(buffers: TFQ6DenseBuffers(words: words, scales: scales, rbRates: rbRates, rbWOffs: rbWOffs, equilibration: .init(su: su, sv: sv), params: params), bias: bias)
    }

    private static func buildSwitchLinear(from experts: [Int: (TFQ6ParsedShard, Int)]) throws -> TFQ6SwitchLinear? {
        guard let maxExpert = experts.keys.max(), let (firstShard, firstIdx) = experts[0] else { return nil }
        let m0 = firstShard.metas[firstIdx]
        guard !m0.isMixed else { return nil }
        let (count, rows, cols) = (maxExpert + 1, Int(m0.rows), Int(m0.cols))
        let (nbr, nbc, r2) = (rows / 128, cols / 128, Int(m0.rateX2))
        let (wPer, sPer) = (Int(m0.wordCount), nbr * nbc)
        var allWords = [UInt32](repeating: 0, count: count * wPer)
        var allScales = [UInt16](repeating: 0, count: count * sPer)
        var allSU: [UInt16]? = m0.hasSU ? [UInt16](repeating: 0x3C00, count: count * cols) : nil
        var allSV: [UInt16]? = m0.hasSV ? [UInt16](repeating: 0x3C00, count: count * rows) : nil
        for e in 0 ..< count {
            guard let (sh, idx) = experts[e] else { continue }
            let m = sh.metas[idx]
            allWords.replaceSubrange((e * wPer) ..< ((e + 1) * wPer), with: sh.words[Int(m.wordOff) ..< (Int(m.wordOff) + wPer)])
            allScales.replaceSubrange((e * sPer) ..< ((e + 1) * sPer), with: sh.scales[Int(m.scOff) ..< (Int(m.scOff) + sPer)])
            if m.hasSU, allSU != nil { allSU?.replaceSubrange((e * cols) ..< ((e + 1) * cols), with: sh.suSv[Int(m.suOff) ..< (Int(m.suOff) + cols)]) }
            if m.hasSV, allSV != nil { allSV?.replaceSubrange((e * rows) ..< ((e + 1) * rows), with: sh.suSv[Int(m.svOff) ..< (Int(m.svOff) + rows)]) }
        }
        let params = TFQ6LayerParams(
            padded: .init(rows, cols), orig: .init(m0.effectiveOrigRows, m0.effectiveOrigCols),
            fixedRateX2: r2, flags: .init(hasSU: allSU != nil, hasSV: allSV != nil, useA8: m0.hasA8)
        )
        let buffers = TFQ6SwitchBuffers(
            words: MLXArray(allWords), scales: MLXArray(allScales).view(dtype: .float16),
            rates: MLXArray([UInt8](repeating: UInt8(r2), count: count * nbr)),
            su: allSU.map { MLXArray($0).view(dtype: .float16) },
            sv: allSV.map { MLXArray($0).view(dtype: .float16) }, params: params
        )
        return TFQ6SwitchLinear(buffers: buffers, expertCount: count)
    }

    private static func moeSwitchPrefix(in named: [String: Module], layerNum: Int) -> String {
        let candidates = [
            "language_model.model.layers.\(layerNum).mlp.switch_mlp",
            "language_model.model.layers.\(layerNum).mlp.experts",
            "model.layers.\(layerNum).mlp.switch_mlp",
            "model.layers.\(layerNum).mlp.experts",
        ]
        for candidate in candidates where named["\(candidate).gate_proj"] != nil || named["\(candidate).up_proj"] != nil {
            return candidate
        }
        return "model.layers.\(layerNum).mlp.experts"
    }

    private static func parseMoELayerIndex(_ filename: String) -> Int? {
        guard filename.hasPrefix("moe_L"), filename.hasSuffix(".tffp6") else { return nil }
        return Int(filename.dropFirst("moe_L".count).dropLast(".tffp6".count))
    }

    private static func parseMoEExpertTensor(_ name: String) -> (String, Int)? {
        guard name.hasPrefix("e"), let dot = name.firstIndex(of: "."),
              let idx = Int(name[name.index(after: name.startIndex) ..< dot]) else { return nil }
        let proj = String(name[name.index(after: dot)...])
        let mapped = switch proj {
        case "gate": "gate_proj"
        case "up": "up_proj"
        case "down": "down_proj"
        default: proj
        }
        return (mapped, idx)
    }
}
