import BasaltCore
import Foundation
import MLX

extension UniversalSourceReader {
    static func resolveStrataFile(at url: URL) -> URL? {
        let fm = FileManager.default
        if url.pathExtension.lowercased() == "strata" {
            let resolved = url.resolvingSymlinksInPath()
            return fm.fileExists(atPath: resolved.path) ? resolved : nil
        }
        let candidate = url.appending(component: "model.strata").resolvingSymlinksInPath()
        if fm.fileExists(atPath: candidate.path) { return candidate }
        if let names = try? fm.contentsOfDirectory(atPath: url.path) {
            for name in names.sorted() where name.lowercased().hasSuffix(".strata") {
                let path = url.appending(component: name).resolvingSymlinksInPath()
                if fm.fileExists(atPath: path.path) { return path }
            }
        }
        return nil
    }

    static func detectStrataIfPresent(at url: URL) throws(BasaltError) -> DetectedSourceCheckpoint? {
        guard let strataURL = resolveStrataFile(at: url) else { return nil }
        let container = try StrataSKContainerFile.read(from: strataURL)
        let attrs = try? FileManager.default.attributesOfItem(atPath: strataURL.resolvingSymlinksInPath().path)
        let bytes = (attrs?[.size] as? Int64) ?? Int64(container.trunkData.count + container.expertBodyData.count)
        let bpw = container.manifest.targetBPW ?? estimateStrataBPW(manifest: container.manifest)
        let hasSK = container.manifest.trunkTensors.contains { StrataSKContainerFile.skCode(forFormatName: $0.format) != nil }
        let inner = hasSK ? String(format: "strata-sk:%.2f", bpw) : "dense:bf16"
        return DetectedSourceCheckpoint(
            format: "strata:\(inner)",
            effectiveBPW: hasSK ? bpw : 16.0,
            totalBytes: bytes,
            requiresCanonicalDecode: true
        )
    }

    static func exportStrataDense(
        from source: URL,
        to output: URL,
        dtype: DType,
        onStep: (@Sendable (String) -> Void)?
    ) async throws -> WeightConverter.Summary {
        guard let strataURL = resolveStrataFile(at: source) else {
            throw BasaltError.modelNotFound(identifier: source.path)
        }
        let container = try StrataSKContainerFile.read(from: strataURL)
        if strataNeedsCanonicalReunpack(container: container) {
            let stage = FileManager.default.temporaryDirectory.appending(path: "basalt-strata-unpack-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: stage) }
            try unpackStrataToStage(container: container, source: source, destination: stage)
            return try await exportCanonicalDense(from: stage, to: output, dtype: dtype, onStep: onStep)
        }
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        if source.pathExtension.lowercased() != "strata" {
            try copyNonWeightSidecars(from: source, to: output)
        }
        try writeStrataSidecarsAndConfig(container: container, source: source, output: output, dtype: dtype)
        var writer = ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(directoryWeightBytes(source))
        for desc in container.manifest.trunkTensors.sorted(by: { $0.name < $1.name }) {
            let arr = try container.decodeTrunkArray(named: desc.name)
            let casted = arr.dtype.isFloatingPoint ? arr.asType(dtype) : arr
            eval(casted)
            summary.tensors += 1
            summary.outputTensors += 1
            summary.bytesAfter += casted.nbytes
            try writer.add([desc.name: casted])
        }
        summary.shards = try writer.finish()
        onStep?("canonical .strata decode wrote \(summary.outputTensors) tensor(s) in \(summary.shards) shard(s)")
        return summary
    }

    private static func strataNeedsCanonicalReunpack(container: StrataSKContainerFile) -> Bool {
        if container.manifest.trunkTensors.contains(where: { ["U32", "I32", "U8"].contains($0.format.uppercased()) }) {
            return true
        }
        guard let cfgText = container.manifest.sidecars?["config.json"],
              let cfgData = cfgText.data(using: .utf8),
              let json = (try? JSONSerialization.jsonObject(with: cfgData)) as? [String: Any],
              let quant = (json["quantization"] as? [String: Any]) ?? (json["quantization_config"] as? [String: Any]),
              let method = (quant["quant_method"] as? String)?.lowercased()
        else { return false }
        return method != "strata-sk"
    }

    private static func unpackStrataToStage(
        container: StrataSKContainerFile,
        source: URL,
        destination: URL
    ) throws {
        try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
        if source.pathExtension.lowercased() != "strata" {
            try copyNonWeightSidecars(from: source, to: destination)
        }
        if let sidecars = container.manifest.sidecars {
            for (name, text) in sidecars where !name.isEmpty {
                try Data(text.utf8).write(to: destination.appending(component: name))
            }
        }
        var writer = ShardWriter(directory: destination, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        for desc in container.manifest.trunkTensors.sorted(by: { $0.name < $1.name }) {
            let arr = try container.decodeTrunkArray(named: desc.name)
            try writer.add([desc.name: arr])
        }
        _ = try writer.finish()
    }

    private static func estimateStrataBPW(manifest: StrataSKManifest) -> Double {
        var totalElements = 0.0
        var totalBits = 0.0
        for t in manifest.trunkTensors {
            let count = Double(max(1, t.shape.reduce(1, *)))
            totalElements += count
            totalBits += Double(t.bytes * 8)
        }
        guard totalElements > 0 else { return 3.0 }
        return totalBits / totalElements
    }

    private static func writeStrataSidecarsAndConfig(
        container: StrataSKContainerFile,
        source: URL,
        output: URL,
        dtype: DType
    ) throws {
        if let sidecars = container.manifest.sidecars {
            for (name, text) in sidecars where !name.isEmpty {
                let dst = output.appending(component: name)
                if name == "config.json",
                   let data = text.data(using: .utf8),
                   var json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] {
                    for key in customConfigKeys { json[key] = nil }
                    json["torch_dtype"] = dtype == .float16 ? "float16" : "bfloat16"
                    try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys]).write(to: dst)
                } else {
                    try Data(text.utf8).write(to: dst)
                }
            }
        }
        let dstConfig = output.appending(component: "config.json")
        if !FileManager.default.fileExists(atPath: dstConfig.path) {
            let srcConfig = source.appending(component: "config.json")
            if FileManager.default.fileExists(atPath: srcConfig.path),
               let raw = try? Data(contentsOf: srcConfig),
               var json = (try? JSONSerialization.jsonObject(with: raw)) as? [String: Any] {
                for key in customConfigKeys { json[key] = nil }
                json["torch_dtype"] = dtype == .float16 ? "float16" : "bfloat16"
                try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys]).write(to: dstConfig)
            }
        }
    }
}
