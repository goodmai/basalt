import BasaltCore
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension NemotronDecisionEngine {
    private struct SafetensorsIndex: Decodable {
        let weightMap: [String: String]

        enum CodingKeys: String, CodingKey {
            case weightMap = "weight_map"
        }
    }

    static func loadSafetensors(in directory: URL) throws(BasaltError) -> (shards: [URL], weights: [String: MLXArray]) {
        let indexURL = directory.appending(component: "model.safetensors.index.json")
        var st = stat()
        if Darwin.lstat(indexURL.path, &st) == 0 {
            return try loadIndexedSafetensors(indexURL: indexURL, directory: directory)
        }
        guard errno == ENOENT else {
            throw .weightsCorrupted(path: indexURL.path, reason: "unable to inspect safetensors index: errno \(errno)")
        }
        return try loadDirectorySafetensors(in: directory)
    }

    private static func loadIndexedSafetensors(
        indexURL: URL,
        directory: URL
    ) throws(BasaltError) -> (shards: [URL], weights: [String: MLXArray]) {
        let data: Data
        do throws(BasaltError) {
            data = try HubPathContainment.readContainedFile(indexURL, under: directory, maxBytes: 33_554_432)
        } catch {
            throw .weightsCorrupted(path: indexURL.path, reason: "invalid safetensors index path or size: \(error.localizedDescription)")
        }
        guard StreamingShardStamp.validMetadata(data) else {
            throw .weightsCorrupted(path: indexURL.path, reason: "malformed or duplicate-key model.safetensors.index.json")
        }
        let index: SafetensorsIndex
        do {
            index = try JSONDecoder().decode(SafetensorsIndex.self, from: data)
        } catch {
            throw .weightsCorrupted(path: indexURL.path, reason: "malformed model.safetensors.index.json: \(error.localizedDescription)")
        }
        guard !index.weightMap.isEmpty else {
            throw .weightsCorrupted(path: indexURL.path, reason: "model.safetensors.index.json weight_map is empty")
        }
        var expectedByShard: [String: Set<String>] = [:]
        for (tensorKey, shardName) in index.weightMap {
            guard isCanonicalShardFilename(shardName) else {
                throw .weightsCorrupted(path: indexURL.path, reason: "unsafe shard filename '\(shardName)' in weight_map")
            }
            expectedByShard[shardName, default: []].insert(tensorKey)
        }
        var shards: [URL] = []
        var weights: [String: MLXArray] = [:]
        for shardName in expectedByShard.keys.sorted() {
            let expectedKeys = expectedByShard[shardName]!
            let resolvedURL = try validatedShardURL(name: shardName, in: directory)
            let loaded = try readShardArrays(at: resolvedURL)
            if Set(loaded.keys) != expectedKeys {
                throw .weightsCorrupted(
                    path: resolvedURL.path,
                    reason: "shard tensor keys do not match model.safetensors.index.json for '\(shardName)'"
                )
            }
            try mergeUnique(loaded, shardPath: resolvedURL.path, into: &weights)
            shards.append(resolvedURL)
        }
        return (shards, weights)
    }

    private static func loadDirectorySafetensors(
        in directory: URL
    ) throws(BasaltError) -> (shards: [URL], weights: [String: MLXArray]) {
        let entries: [String]
        do {
            entries = try FileManager.default.contentsOfDirectory(atPath: directory.path)
        } catch {
            throw .weightsCorrupted(path: directory.path, reason: "could not list model directory: \(error.localizedDescription)")
        }
        let shardNames = entries.filter { $0.hasSuffix(".safetensors") && !$0.hasPrefix(".") }.sorted()
        guard !shardNames.isEmpty else {
            throw .weightsCorrupted(path: directory.path, reason: "no .safetensors shards found for Nemotron Decision")
        }
        var shards: [URL] = []
        var weights: [String: MLXArray] = [:]
        for shardName in shardNames {
            guard isCanonicalShardFilename(shardName) else {
                throw .weightsCorrupted(path: directory.path, reason: "unsafe shard filename '\(shardName)'")
            }
            let resolvedURL = try validatedShardURL(name: shardName, in: directory)
            let loaded = try readShardArrays(at: resolvedURL)
            try mergeUnique(loaded, shardPath: resolvedURL.path, into: &weights)
            shards.append(resolvedURL)
        }
        return (shards, weights)
    }

    private static func isCanonicalShardFilename(_ name: String) -> Bool {
        guard !name.isEmpty,
              !name.hasPrefix("."),
              name.hasSuffix(".safetensors"),
              name != "..",
              !name.contains("/"),
              !name.contains("\\"),
              !name.contains("\0") else {
            return false
        }
        return name == URL(fileURLWithPath: name).lastPathComponent
    }

    private static func validatedShardURL(name: String, in directory: URL) throws(BasaltError) -> URL {
        let shardURL = directory.appending(component: name)
        guard HubPathContainment.isContainedOrHubBlob(shardURL, under: directory),
              let resolvedPath = HubPathContainment.canonicalPath(shardURL.path) else {
            throw .weightsCorrupted(path: shardURL.path, reason: "shard path escapes model directory or is missing")
        }
        var st = stat()
        guard Darwin.lstat(resolvedPath, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw .weightsCorrupted(path: shardURL.path, reason: "shard path does not resolve to a regular file")
        }
        return shardURL
    }

    private static func readShardArrays(at url: URL) throws(BasaltError) -> [String: MLXArray] {
        do {
            return try MLX.loadArrays(url: url)
        } catch {
            throw .weightsCorrupted(path: url.path, reason: "failed to load shard: \(error.localizedDescription)")
        }
    }

    private static func mergeUnique(
        _ loaded: [String: MLXArray],
        shardPath: String,
        into weights: inout [String: MLXArray]
    ) throws(BasaltError) {
        for (key, value) in loaded {
            guard weights[key] == nil else {
                throw .weightsCorrupted(path: shardPath, reason: "duplicate tensor key '\(key)' across safetensors shards")
            }
            weights[key] = value
        }
    }
}

extension NemotronDecisionEngine {
    static func installAndValidateQuantization(
        in directory: URL,
        configData: Data,
        model: NemotronDecisionModel,
        weights: [String: MLXArray]
    ) throws(BasaltError) {
        let configPath = directory.appending(component: "config.json").path
        guard let json = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: configPath, reason: "config.json is not a JSON object")
        }
        let preScalePaths = preScaleModulePaths(in: weights)
        if json[MACaQNativeLoader.configKey] != nil {
            guard let manifest = (try? JSONDecoder().decode(MACaQNativeLoader.WrapperConfig.self, from: configData))?.macaqQuantization,
                  manifest.version == 1 else {
                throw .modelConfigurationInvalid(path: configPath, reason: "invalid macaq_quantization manifest or unsupported version")
            }
            let manifestPaths = Set(manifest.modules.keys)
            guard manifestPaths == preScalePaths else {
                let missing = preScalePaths.subtracting(manifestPaths).sorted()
                let unexpected = manifestPaths.subtracting(preScalePaths).sorted()
                throw .weightsCorrupted(
                    path: directory.path,
                    reason: "macaq_quantization manifest mismatch with .pre_scale weights (missing=\(missing), unexpected=\(unexpected))"
                )
            }
            for (path, spec) in manifest.modules.sorted(by: { $0.key < $1.key }) {
                try validateMACaQWeights(path: path, spec: spec, weights: weights)
            }
            try MACaQNativeLoader.install(manifest.modules, in: model)
        } else if !preScalePaths.isEmpty {
            throw .weightsCorrupted(
                path: directory.path,
                reason: "checkpoint contains .pre_scale weights without macaq_quantization manifest"
            )
        }
        if json["quantization"] != nil || json["quantization_config"] != nil {
            let base: BaseConfiguration
            do {
                base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData)
            } catch {
                throw .modelConfigurationInvalid(path: configPath, reason: "invalid quantization config: \(error.localizedDescription)")
            }
            if let perLayer = base.perLayerQuantization {
                let scaleKeys = Set(weights.keys.filter { $0.hasSuffix(".scales") })
                let globalScaleKeys = Set(weights.keys.filter { $0.hasSuffix(".global_scale") })
                try MACaQNativeLoader.installUntouchedQuantized(
                    perLayer: perLayer,
                    scaleKeys: scaleKeys,
                    globalScaleKeys: globalScaleKeys,
                    in: model
                )
            }
        }
    }

    private static func preScaleModulePaths(in weights: [String: MLXArray]) -> Set<String> {
        let suffix = ".pre_scale"
        var paths: Set<String> = []
        for key in weights.keys where key.hasSuffix(suffix) {
            paths.insert(String(key.dropLast(suffix.count)))
        }
        return paths
    }

    private static func validateMACaQWeights(
        path: String,
        spec: MACaQLayerSpec,
        weights: [String: MLXArray]
    ) throws(BasaltError) {
        guard let qMode = QuantizationMode(rawValue: spec.mode) else {
            throw .weightsCorrupted(path: path, reason: "unsupported MACaQ mode '\(spec.mode)'")
        }
        let floating: Set<DType> = [.bfloat16, .float16, .float32]
        guard let preScale = weights["\(path).pre_scale"], floating.contains(preScale.dtype) else {
            throw .weightsCorrupted(path: path, reason: "missing or non-floating .pre_scale tensor")
        }
        guard let packed = weights["\(path).weight"], packed.dtype == .uint32 else {
            throw .weightsCorrupted(path: path, reason: "missing or non-uint32 packed .weight tensor")
        }
        guard let scales = weights["\(path).scales"] else {
            throw .weightsCorrupted(path: path, reason: "missing .scales tensor")
        }
        if let declared = spec.scaleDType, "\(scales.dtype)" != declared {
            throw .weightsCorrupted(path: path, reason: "scale_dtype '\(declared)' mismatches tensor dtype '\(scales.dtype)'")
        }
        switch qMode {
        case .affine:
            guard floating.contains(scales.dtype),
                  let biases = weights["\(path).biases"],
                  floating.contains(biases.dtype) else {
                throw .weightsCorrupted(path: path, reason: "invalid affine .scales/.biases tensors")
            }
        case .mxfp4, .mxfp8:
            guard scales.dtype == .uint8, weights["\(path).biases"] == nil else {
                throw .weightsCorrupted(path: path, reason: "invalid \(spec.mode) .scales dtype or unexpected .biases")
            }
        default:
            throw .weightsCorrupted(path: path, reason: "unsupported MACaQ mode '\(spec.mode)'")
        }
        if (spec.levels == true || spec.perExpertLevels == true), weights["\(path).levels"] == nil {
            throw .weightsCorrupted(path: path, reason: "missing .levels tensor required by MACaQ spec")
        }
        if spec.codebookSize != nil, weights["\(path).codebook"] == nil {
            throw .weightsCorrupted(path: path, reason: "missing .codebook tensor required by MACaQ spec")
        }
    }
}
