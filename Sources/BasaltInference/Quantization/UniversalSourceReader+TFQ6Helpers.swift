import BasaltCore
import Foundation
import MLX

extension UniversalSourceReader {
    static func writeStackedMoEBuckets(
        _ buckets: [String: [Int: MLXArray]], shardName: String, layerNum: Int?, ctx: inout TFQ6ExportContext
    ) throws {
        let shardManifest = ctx.moeManifest[shardName] ?? [:]
        for proj in buckets.keys.sorted() {
            guard let expertMap = buckets[proj], !expertMap.isEmpty else { continue }
            let meta = shardManifest[proj]
            let count = (meta?["num_experts"] as? NSNumber)?.intValue ?? expertMap.count
            guard count > 0, expertMap.count == count else {
                throw BasaltError.invalidRequestStructure(details: "TFQ6 MoE \(shardName):\(proj) expected \(count) experts, got \(expertMap.count)")
            }
            var slices = [MLXArray]()
            slices.reserveCapacity(count)
            var refShape: [Int]?
            for e in 0 ..< count {
                guard let arr = expertMap[e] else {
                    throw BasaltError.invalidRequestStructure(details: "TFQ6 MoE \(shardName):\(proj) missing expert \(e)")
                }
                if let refShape, arr.shape != refShape {
                    throw BasaltError.invalidRequestStructure(details: "TFQ6 MoE \(shardName):\(proj) expert \(e) shape \(arr.shape) != \(refShape)")
                }
                refShape = arr.shape
                slices.append(arr)
            }
            let stackedArr = stacked(slices, axis: 0)
            eval(stackedArr)
            let outKey = try resolveMoEExportKey(proj: proj, shardName: shardName, layerNum: layerNum, meta: meta)
            if meta != nil {
                guard ctx.consumedMoEEntries.insert("\(shardName):\(proj)").inserted else {
                    throw BasaltError.invalidRequestStructure(details: "TFQ6 duplicate MoE entry: \(shardName):\(proj)")
                }
            }
            try recordUniqueTFQ6OutputKey(outKey, seenKeys: &ctx.seenKeys)
            ctx.summary.tensors += count; ctx.summary.outputTensors += 1; ctx.summary.bytesAfter += stackedArr.nbytes
            try ctx.writer.add([outKey: stackedArr])
        }
    }

    static func parseRawMoETensor(_ name: String) -> (String, Int)? {
        guard name.hasPrefix("e"), let dot = name.firstIndex(of: "."),
              let idx = Int(name[name.index(after: name.startIndex) ..< dot]), idx >= 0 else { return nil }
        let proj = String(name[name.index(after: dot)...])
        guard !proj.isEmpty else { return nil }
        return (proj, idx)
    }

    static func resolveMoEExportKey(
        proj: String, shardName: String, layerNum: Int?, meta: [String: Any]?
    ) throws -> String {
        if let key = meta?["key"] as? String, !key.isEmpty {
            return key
        }
        guard let layerNum else {
            throw BasaltError.invalidRequestStructure(details: "TFQ6 MoE \(shardName):\(proj) missing manifest key and layer index")
        }
        let mapped = switch proj {
        case "gate": "gate_proj"
        case "up": "up_proj"
        case "down": "down_proj"
        default: proj
        }
        return "model.layers.\(layerNum).mlp.switch_mlp.\(mapped).weight"
    }

    static func verifyExportManifestCoverage(ctx: TFQ6ExportContext) throws {
        var missing = [String]()
        for shardName in ctx.moeManifest.keys.sorted() {
            for proj in (ctx.moeManifest[shardName] ?? [:]).keys.sorted() where !ctx.consumedMoEEntries.contains("\(shardName):\(proj)") {
                missing.append("\(shardName):\(proj)")
            }
        }
        for alias in ctx.tensorNameMap.keys.sorted() where !ctx.consumedAliases.contains(alias) {
            missing.append("alias:\(alias)")
        }
        guard missing.isEmpty else {
            throw BasaltError.invalidRequestStructure(
                details: "TFQ6 missing declared manifest/alias entries: \(missing.prefix(8).joined(separator: ", "))"
            )
        }
    }

    static func recordUniqueTFQ6OutputKey(_ key: String, seenKeys: inout Set<String>) throws {
        guard seenKeys.insert(key).inserted else {
            throw BasaltError.invalidRequestStructure(details: "TFQ6 canonical decode duplicate output key: \(key)")
        }
    }

    static func exportTFQ6ResidualShard(
        url: URL, companions: inout ShardCompanions, ctx: inout TFQ6ExportContext
    ) throws {
        let arrays = try loadArrays(url: url)
        let overrides = ctx.residualQuant?["overrides"] as? [String: [String: Any]]
        let defBits = (ctx.residualQuant?["bits"] as? NSNumber)?.intValue ?? 4
        let defGroup = (ctx.residualQuant?["group_size"] as? NSNumber)?.intValue ?? 64
        for key in arrays.keys.sorted() where !UniversalModelConverter.isTFQ6CompanionKey(key) {
            guard let arr = arrays[key] else { continue }
            let outArr: MLXArray
            if key.hasSuffix(".weight"), arr.dtype == .uint32 {
                let base = String(key.dropLast(".weight".count))
                guard let scales = try companions.tensor("\(base).scales", in: arrays, shard: url) else {
                    throw BasaltError.invalidRequestStructure(details: "missing scales for quantized residual \(key)")
                }
                let biases = try companions.tensor("\(base).biases", in: arrays, shard: url)
                let ovr = overrides?[base]
                let bits = (ovr?["bits"] as? NSNumber)?.intValue ?? defBits
                let group = (ovr?["group_size"] as? NSNumber)?.intValue ?? defGroup
                let mode: QuantizationMode = biases == nil ? .mxfp4 : .affine
                outArr = dequantized(arr, scales: scales, biases: biases, groupSize: group, bits: bits, mode: mode).asType(ctx.dtype)
            } else {
                outArr = arr.dtype.isFloatingPoint ? arr.asType(ctx.dtype) : arr
            }
            eval(outArr)
            try recordUniqueTFQ6OutputKey(key, seenKeys: &ctx.seenKeys)
            ctx.summary.tensors += 1; ctx.summary.outputTensors += 1; ctx.summary.bytesAfter += outArr.nbytes
            try ctx.writer.add([key: outArr])
        }
    }
}
