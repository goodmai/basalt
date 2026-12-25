import BasaltCore
import Foundation
import MLX

extension UniversalModelConverter {
    static func resolveUniqueMoEProjShortName(
        base: String, shardName: String, manifest: inout [String: [String: [String: Any]]], numExperts: Int, key: String
    ) throws -> String {
        let baseProj = tfq6MoEProjectionShortName(base)
        var shardMap = manifest[shardName] ?? [:]
        var chosen = baseProj
        if let existing = shardMap[chosen], (existing["base"] as? String) != base {
            var suffix = 2
            while let cand = shardMap["\(baseProj)_\(suffix)"], (cand["base"] as? String) != base { suffix += 1 }
            chosen = "\(baseProj)_\(suffix)"
        }
        guard String(format: "e%03d.%@", max(0, numExperts - 1), chosen).utf8.count <= 55 else {
            throw BasaltError.invalidRequestStructure(details: "TFQ6 MoE projection name too long: \(base)")
        }
        shardMap[chosen] = ["key": key, "base": base, "num_experts": numExperts]
        manifest[shardName] = shardMap
        return chosen
    }

    static func writeTFQ6Config(_ req: TFQ6ConfigWriteRequest) throws {
        var json = (try JSONSerialization.jsonObject(with: Data(contentsOf: req.sourceURL.appending(component: "config.json"))) as? [String: Any]) ?? [:]
        var qMeta: [String: Any] = [
            "quant_method": "tfq6", "mode": "tfq6", "format_version": 6,
            "rate_x2": req.rateX2, "bits": max(1, Int((Double(req.rateX2) * 0.5).rounded(.down))),
            "bpw": Double(req.rateX2) * 0.5, "equilibrate": req.equilibrate,
            "mean_snr_db": req.meanSNR, "spec_url": "https://github.com/ashhart/TFQ/blob/main/FORMAT_TFP6.md",
        ]
        if req.residualHasQuant {
            var rq: [String: Any] = ["bits": 4, "group_size": 64, "ple_bits": req.pleBits]
            if !req.residualOverrides.isEmpty { rq["overrides"] = req.residualOverrides }
            qMeta["residual_quantization"] = rq
        }
        if !req.moeManifest.isEmpty { qMeta["moe_manifest"] = req.moeManifest }
        if !req.tensorNameMap.isEmpty { qMeta["tensor_name_map"] = req.tensorNameMap }
        json["quantization"] = qMeta
        json.removeValue(forKey: "macaq_quantization")
        json.removeValue(forKey: "quantization_config")
        try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
            .write(to: req.outputURL.appending(component: "config.json"))
    }
}
