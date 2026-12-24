import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum TFQ6NativeLoader {
    package static let configKey = "tfq6"
    package static let quantMethod = "tfq6"

    package static func isTFQ6Directory(_ directory: URL) -> Bool {
        if let cfg = ModelCache.config(at: directory),
           let q = cfg["quantization"] as? [String: Any],
           let m = (q["quant_method"] as? String) ?? (q["mode"] as? String),
           m.lowercased() == "tfq6" || m.lowercased() == "tfp6" {
            return true
        }
        guard let items = try? FileManager.default.contentsOfDirectory(atPath: directory.path) else {
            return false
        }
        return items.contains { $0.hasSuffix(".tffp6") }
    }

    package static func shardURLs(in directory: URL) -> [URL] {
        guard let items = try? FileManager.default.contentsOfDirectory(atPath: directory.path) else {
            return []
        }
        return items
            .filter { $0.hasSuffix(".tffp6") }
            .sorted()
            .map { directory.appending(component: $0) }
    }

    package static func loadContainer(
        from directory: URL,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContainer? {
        guard isTFQ6Directory(directory) else { return nil }
        let tfqShards = shardURLs(in: directory)
        guard !tfqShards.isEmpty else { return nil }
        let configuration = try Data(contentsOf: directory.appending(component: "config.json"))
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configuration)
        var failure: (any Error)?
        for family in ExpertStreamingLoader.families where await family.types.contains(base.modelType) {
            do {
                let model = try await family.types.createModel(configuration: configuration, modelType: base.modelType)
                try installResidualsAndTFQ6(tfqShards, on: model, directory: directory)
                eval(model)
                Memory.clearCache()
                let registry = ModelTypeRegistry<any LanguageModel>(creators: [base.modelType: { _ in model }])
                let tokenizer = try await tokenizerLoader.load(from: directory)
                let ctx = ModelContext(configuration: ModelConfiguration(directory: directory), model: model, processor: nil, tokenizer: tokenizer)
                _ = registry
                return ModelContainer(context: ctx)
            } catch {
                failure = error
            }
        }
        throw failure ?? BasaltError.inferenceError("TFQ6 native: no model factory knows model_type \(base.modelType)")
    }

    private static func installResidualsAndTFQ6(
        _ tfqShards: [URL],
        on model: any LanguageModel,
        directory: URL
    ) throws {
        let residuals = UniversalSourceReader.shardNames(in: directory)
        var weights = [String: MLXArray]()
        for name in residuals {
            let shard = try loadArrays(url: directory.appending(component: name))
            for (k, v) in shard { weights[k] = v }
        }
        if !weights.isEmpty {
            let sanitized = model.sanitize(weights: weights)
            applyResidualQuantization(on: model, weights: sanitized, directory: directory)
            model.update(parameters: ModuleParameters.unflattened(sanitized), verify: .none)
        }
        try applyShards(tfqShards, to: model, directory: directory)
    }

    private static func applyResidualQuantization(on model: Module, weights: [String: MLXArray], directory: URL) {
        let cfg = ModelCache.config(at: directory)
        let quant = cfg?["quantization"] as? [String: Any]
        guard let rq = quant?["residual_quantization"] as? [String: Any],
              let defaultBits = (rq["bits"] as? NSNumber)?.intValue,
              let defaultGroup = (rq["group_size"] as? NSNumber)?.intValue else {
            return
        }
        let overrides = rq["overrides"] as? [String: [String: Any]] ?? [:]
        MLXNN.quantize(
            model: model,
            groupSize: defaultGroup,
            bits: defaultBits,
            filter: { path, module in
                guard weights["\(path).scales"] != nil else { return false }
                return module is Linear || module is Embedding || module is SwitchLinear
            }
        )
        for (path, spec) in overrides {
            guard let b = (spec["bits"] as? NSNumber)?.intValue,
                  let g = (spec["group_size"] as? NSNumber)?.intValue,
                  let mod = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })[path] else {
                continue
            }
            if mod is Embedding {
                MLXNN.quantize(model: model, groupSize: g, bits: b, filter: { p, _ in p == path })
            }
        }
    }

    package static func applyShards(_ shardURLs: [URL], to model: Module, directory: URL) throws {
        var linearMap = [String: TFQ6Linear]()
        var moeBuckets = [String: [Int: (TFQ6ParsedShard, Int)]]()
        var shardCache = [TFQ6ParsedShard]()
        for url in shardURLs {
            let data = try Data(contentsOf: url, options: .mappedIfSafe)
            let parsed = try TFQ6ParsedShard.parse(data: data, verifyChecksums: true)
            let shardIdx = shardCache.count
            shardCache.append(parsed)
            if url.lastPathComponent.hasPrefix("moe_L"),
               let layerNum = parseMoELayerIndex(url.lastPathComponent) {
                for (metaIdx, meta) in parsed.metas.enumerated() {
                    if let (projName, expertIdx) = parseMoEExpertTensor(meta.name) {
                        let base = moeSwitchPrefix(in: model, layerNum: layerNum)
                        let key = "\(base).\(projName)"
                        moeBuckets[key, default: [:]][expertIdx] = (parsed, metaIdx)
                    } else if meta.name.hasPrefix("shared.") {
                        let proj = String(meta.name.dropFirst("shared.".count))
                        let key = "model.layers.\(layerNum).mlp.shared_expert.\(proj)"
                        linearMap[key] = buildLinear(from: parsed, metaIndex: metaIdx)
                    }
                }
            } else {
                for metaIdx in 0 ..< parsed.metas.count {
                    let meta = parsed.metas[metaIdx]
                    linearMap[meta.name] = buildLinear(from: parsed, metaIndex: metaIdx)
                }
            }
            _ = shardIdx
        }
        var switchMap = [String: TFQ6SwitchLinear]()
        for (path, experts) in moeBuckets {
            if let sw = try buildSwitchLinear(from: experts) {
                switchMap[path] = sw
            }
        }
        var updates = [(String, Module)]()
        for (path, mod) in linearMap { updates.append((path, mod)) }
        for (path, mod) in switchMap { updates.append((path, mod)) }
        if !updates.isEmpty {
            model.update(modules: ModuleChildren.unflattened(updates))
        }
        _ = directory
    }

    package static func buildLinear(from shard: TFQ6ParsedShard, metaIndex: Int) -> TFQ6Linear {
        let meta = shard.metas[metaIndex]
        let rows = Int(meta.rows)
        let cols = Int(meta.cols)
        let nbr = rows / 128
        let nbc = cols / 128
        let wStart = Int(meta.wordOff)
        let wEnd = wStart + Int(meta.wordCount)
        let words = MLXArray(Array(shard.words[wStart ..< wEnd]))
        let sStart = Int(meta.scOff)
        let sEnd = sStart + nbr * nbc
        let scales = MLXArray(Array(shard.scales[sStart ..< sEnd])).view(.float16)
        let rbRates: MLXArray
        let rbWOffs: MLXArray
        if meta.isMixed, let rb = shard.rowBlockMetas[metaIndex] {
            rbRates = MLXArray(rb.rates)
            rbWOffs = MLXArray(Array(rb.wordOffs.dropLast()))
        } else {
            let r = Int(meta.rateX2)
            rbRates = MLXArray([UInt8](repeating: UInt8(r), count: nbr))
            let rowWords = UInt64(nbc * 256 * r)
            rbWOffs = MLXArray((0 ..< nbr).map { UInt64($0) * rowWords })
        }
        let su = meta.hasSU ? MLXArray(Array(shard.suSv[Int(meta.suOff) ..< (Int(meta.suOff) + cols)])).view(.float16) : nil
        let sv = meta.hasSV ? MLXArray(Array(shard.suSv[Int(meta.svOff) ..< (Int(meta.svOff) + rows)])).view(.float16) : nil
        let params = TFQ6LayerParams(
            rows: rows, cols: cols,
            origRows: meta.effectiveOrigRows, origCols: meta.effectiveOrigCols,
            fixedRateX2: meta.isMixed ? 0 : Int(meta.rateX2),
            hasSU: meta.hasSU, hasSV: meta.hasSV, useA8: meta.hasA8
        )
        return TFQ6Linear(words: words, scales: scales, rbRates: rbRates, rbWOffs: rbWOffs, su: su, sv: sv, params: params)
    }

    private static func buildSwitchLinear(
        from experts: [Int: (TFQ6ParsedShard, Int)]
    ) throws -> TFQ6SwitchLinear? {
        guard let maxExpert = experts.keys.max() else { return nil }
        let count = maxExpert + 1
        guard let (firstShard, firstIdx) = experts[0] else { return nil }
        let firstMeta = firstShard.metas[firstIdx]
        guard !firstMeta.isMixed else { return nil }
        let rows = Int(firstMeta.rows)
        let cols = Int(firstMeta.cols)
        let nbr = rows / 128
        let nbc = cols / 128
        let r2 = Int(firstMeta.rateX2)
        let wordsPerExpert = Int(firstMeta.wordCount)
        let scalesPerExpert = nbr * nbc
        var allWords = [UInt32](repeating: 0, count: count * wordsPerExpert)
        var allScales = [UInt16](repeating: 0, count: count * scalesPerExpert)
        var allRates = [UInt8](repeating: UInt8(r2), count: count * nbr)
        var allSU: [UInt16]? = firstMeta.hasSU ? [UInt16](repeating: 0x3C00, count: count * cols) : nil
        var allSV: [UInt16]? = firstMeta.hasSV ? [UInt16](repeating: 0x3C00, count: count * rows) : nil
        for e in 0 ..< count {
            guard let (sh, idx) = experts[e] else { continue }
            let m = sh.metas[idx]
            let ws = Int(m.wordOff)
            let ss = Int(m.scOff)
            allWords.replaceSubrange((e * wordsPerExpert) ..< ((e + 1) * wordsPerExpert), with: sh.words[ws ..< (ws + wordsPerExpert)])
            allScales.replaceSubrange((e * scalesPerExpert) ..< ((e + 1) * scalesPerExpert), with: sh.scales[ss ..< (ss + scalesPerExpert)])
            if m.hasSU, allSU != nil {
                let u0 = Int(m.suOff)
                allSU?.replaceSubrange((e * cols) ..< ((e + 1) * cols), with: sh.suSv[u0 ..< (u0 + cols)])
            }
            if m.hasSV, allSV != nil {
                let v0 = Int(m.svOff)
                allSV?.replaceSubrange((e * rows) ..< ((e + 1) * rows), with: sh.suSv[v0 ..< (v0 + rows)])
            }
        }
        let params = TFQ6LayerParams(
            rows: rows, cols: cols,
            origRows: firstMeta.effectiveOrigRows, origCols: firstMeta.effectiveOrigCols,
            fixedRateX2: r2, hasSU: allSU != nil, hasSV: allSV != nil, useA8: firstMeta.hasA8
        )
        return TFQ6SwitchLinear(
            words: MLXArray(allWords),
            scales: MLXArray(allScales).view(.float16),
            rbRates: MLXArray(allRates),
            su: allSU.map { MLXArray($0).view(.float16) },
            sv: allSV.map { MLXArray($0).view(.float16) },
            expertCount: count,
            params: params
        )
    }

    private static func parseMoELayerIndex(_ filename: String) -> Int? {
        guard filename.hasPrefix("moe_L"), filename.hasSuffix(".tffp6") else { return nil }
        let inner = filename.dropFirst("moe_L".count).dropLast(".tffp6".count)
        return Int(inner)
    }

    private static func moeSwitchPrefix(in model: Module, layerNum: Int) -> String {
        let named = Set(model.namedModules().map(\.0))
        let switchPath = "model.layers.\(layerNum).mlp.switch_mlp"
        if named.contains("\(switchPath).gate_proj") || named.contains("\(switchPath).up_proj") {
            return switchPath
        }
        return "model.layers.\(layerNum).mlp.experts"
    }

    private static func parseMoEExpertTensor(_ name: String) -> (String, Int)? {
        guard name.hasPrefix("e"), let dot = name.firstIndex(of: ".") else { return nil }
        let numStr = name[name.index(after: name.startIndex) ..< dot]
        guard let idx = Int(numStr) else { return nil }
        let proj = String(name[name.index(after: dot)...])
        let mapped: String
        switch proj {
        case "gate": mapped = "gate_proj"
        case "up": mapped = "up_proj"
        case "down": mapped = "down_proj"
        default: mapped = proj
        }
        return (mapped, idx)
    }
}
