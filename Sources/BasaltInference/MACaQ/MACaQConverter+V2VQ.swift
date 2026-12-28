import BasaltCore
import Foundation

package enum MACaQConverterV2VQ {
    package static func convert(
        request: ModelConversionRequest,
        layout: MACaQVQLayout,
        groupSize: Int,
        workingSource: URL,
        outputURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> (shards: Int, bytesAfter: Int64) {
        try QuantizationTarget.macaqVectorCodebookV2(layout: layout, groupSize: groupSize).validateMACaQV2()
        try request.validateMACaQV2()
        if DiTBlockQuantizer.isDiTCheckpoint(workingSource) {
            throw BasaltError.invalidRequestStructure(
                details: "macaq-vq v2 (\(layout.rawValue)) is not supported for DiT checkpoints yet")
        }
        var cfg = MACaQConfig()
        cfg.groupSize = groupSize
        if let blk = request.hadamardBlock { cfg.hadamardBlock = blk }
        if let alpha = request.alpha { cfg.alpha = alpha }
        let res = try await MACaQRefiner.convertDirectory(
            source: workingSource,
            output: outputURL,
            targetMode: .vectorCodebookV2(layout: layout),
            calibrationText: request.calibrationText,
            config: cfg
        ) { step in
            onProgress(.init(phase: "quantizing", completed: 2, total: 4, message: step))
        }
        try normalizeAndValidateManifest(at: outputURL, layout: layout, groupSize: groupSize)
        return (res.shards, Int64(res.bytesAfter))
    }

    package static func validateEmittedManifest(
        at outputURL: URL,
        layout: MACaQVQLayout,
        groupSize: Int
    ) throws(BasaltError) {
        let configURL = outputURL.appending(component: "config.json")
        let config = try readConfigJSON(at: configURL)
        try validateManifestJSON(config, layout: layout, groupSize: groupSize, path: configURL.path)
    }

    private static func normalizeAndValidateManifest(
        at outputURL: URL,
        layout: MACaQVQLayout,
        groupSize: Int
    ) throws(BasaltError) {
        let configURL = outputURL.appending(component: "config.json")
        var config = try readConfigJSON(at: configURL)
        if try backfillDerivedV2Fields(in: &config, layout: layout, path: configURL.path) {
            do {
                let encoded = try JSONSerialization.data(withJSONObject: config, options: [.prettyPrinted, .sortedKeys])
                try encoded.write(to: configURL, options: .atomic)
            } catch {
                throw .modelConfigurationInvalid(path: configURL.path, reason: "failed writing normalized MACaQ-VQ v2 config.json")
            }
        }
        try validateManifestJSON(config, layout: layout, groupSize: groupSize, path: configURL.path)
    }

    private static func backfillDerivedV2Fields(
        in config: inout [String: Any],
        layout: MACaQVQLayout,
        path: String
    ) throws(BasaltError) -> Bool {
        guard var macaq = config[MACaQNativeLoader.configKey] as? [String: Any],
              var modules = macaq["modules"] as? [String: Any] else {
            throw .modelConfigurationInvalid(path: path, reason: "missing \(MACaQNativeLoader.configKey).modules manifest")
        }
        var changed = false
        for name in modules.keys.sorted() {
            guard var spec = modules[name] as? [String: Any] else { continue }
            guard (spec["vq_layout"] as? String) == layout.rawValue else { continue }
            if spec["vector_dim"] == nil {
                spec["vector_dim"] = layout.vectorDim
                changed = true
            }
            if spec["num_codebooks"] == nil {
                spec["num_codebooks"] = layout.numCodebooks
                changed = true
            }
            if layout.isSigned, spec["vq_sign_bits"] == nil {
                spec["vq_sign_bits"] = layout.signBits
                changed = true
            }
            modules[name] = spec
        }
        if changed {
            macaq["modules"] = modules
            config[MACaQNativeLoader.configKey] = macaq
        }
        return changed
    }

    package static func validateManifestJSON(
        _ config: [String: Any],
        layout: MACaQVQLayout,
        groupSize: Int,
        path: String
    ) throws(BasaltError) {
        try QuantizationTarget.macaqVectorCodebookV2(layout: layout, groupSize: groupSize).validateMACaQV2()
        guard let macaq = config[MACaQNativeLoader.configKey] as? [String: Any],
              let modules = macaq["modules"] as? [String: Any] else {
            throw .modelConfigurationInvalid(path: path, reason: "missing \(MACaQNativeLoader.configKey).modules manifest")
        }
        if let topRaw = macaq["vq_layout"] {
            guard let topLayout = topRaw as? String, topLayout == layout.rawValue else {
                throw .modelConfigurationInvalid(path: path, reason: "conflicting top-level vq_layout in MACaQ-VQ v2 manifest")
            }
        }
        var verifiedCount = 0
        for name in modules.keys.sorted() {
            guard let spec = modules[name] as? [String: Any] else {
                throw .modelConfigurationInvalid(path: name, reason: "malformed MACaQ module entry")
            }
            guard spec["codebook_size"] != nil || spec["vq_layout"] != nil else { continue }
            try validateModuleSpec(name: name, spec: spec, layout: layout, groupSize: groupSize)
            verifiedCount += 1
        }
        guard verifiedCount > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "MACaQ-VQ v2 export quantized zero codebook layers")
        }
    }

    private static func validateModuleSpec(
        name: String,
        spec: [String: Any],
        layout: MACaQVQLayout,
        groupSize: Int
    ) throws(BasaltError) {
        guard (spec["vq_layout"] as? String) == layout.rawValue else {
            throw .modelConfigurationInvalid(path: name, reason: "expected vq_layout '\(layout.rawValue)'")
        }
        guard strictInt(spec["vector_dim"]) == layout.vectorDim else {
            throw .modelConfigurationInvalid(path: name, reason: "expected vector_dim \(layout.vectorDim)")
        }
        guard strictInt(spec["num_codebooks"]) == layout.numCodebooks else {
            throw .modelConfigurationInvalid(path: name, reason: "expected num_codebooks \(layout.numCodebooks)")
        }
        guard strictInt(spec["group_size"]) == groupSize else {
            throw .modelConfigurationInvalid(path: name, reason: "expected group_size \(groupSize)")
        }
        guard let entries = strictInt(spec["codebook_size"]),
              layout.expectedCodebookEntries.contains(entries) else {
            throw .modelConfigurationInvalid(path: name, reason: "invalid codebook_size for layout '\(layout.rawValue)'")
        }
        if layout.isSigned {
            guard strictInt(spec["vq_sign_bits"]) == layout.signBits else {
                throw .modelConfigurationInvalid(path: name, reason: "expected vq_sign_bits \(layout.signBits) for signed layout '\(layout.rawValue)'")
            }
        } else if spec["vq_sign_bits"] != nil {
            throw .modelConfigurationInvalid(path: name, reason: "unexpected vq_sign_bits for unsigned layout '\(layout.rawValue)'")
        }
    }

    private static func readConfigJSON(at configURL: URL) throws(BasaltError) -> [String: Any] {
        guard let data = try? Data(contentsOf: configURL),
              let config = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "missing or unreadable config.json after MACaQ-VQ v2 export")
        }
        return config
    }

    private static func strictInt(_ raw: Any?) -> Int? {
        guard let num = raw as? NSNumber,
              CFGetTypeID(num) != CFBooleanGetTypeID(),
              !CFNumberIsFloatType(num) else { return nil }
        return num.intValue
    }
}
