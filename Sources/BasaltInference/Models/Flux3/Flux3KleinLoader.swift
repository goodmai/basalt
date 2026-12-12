import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct Flux3DummyTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        throw MLXLMCommon.TokenizerError.missingChatTemplate
    }
}

struct Flux3InputProcessor: UserInputProcessor {
    func prepare(input: UserInput) throws -> LMInput {
        throw BasaltError.invalidRequestStructure(
            details: "flux3_klein is a flow-map image transformer and does not generate chat tokens")
    }
}

package enum Flux3KleinLoader {
    package static func isRealFlux3Directory(_ directory: URL) -> Bool {
        for candidate in [directory.appending(path: "transformer/config.json"), directory.appending(component: "config.json")] {
            guard Flux3KleinConfiguration.isContainedOrHubBlob(candidate, under: directory),
                  ImageStrictWeightLoader.isRegularFile(candidate),
                  let data = try? Data(contentsOf: candidate.resolvingSymlinksInPath()),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                continue
            }
            if isRealFlux3ConfigJSON(json) {
                return true
            }
        }
        return hasRealFlux3ShardKeys(in: directory)
    }

    package static func loadContainer(from directory: URL) async throws -> ModelContainer? {
        guard isFlux3EngineTarget(in: directory) else { return nil }
        let config = try Flux3KleinConfiguration.load(from: directory)
        let (model, _) = try loadTransformer(directory: directory, config: config)
        let context = ModelContext(
            configuration: ModelConfiguration(directory: directory),
            model: model,
            processor: Flux3InputProcessor(),
            tokenizer: Flux3DummyTokenizer()
        )
        return ModelContainer(context: context)
    }

    package static func loadTransformer(
        directory: URL,
        config: Flux3KleinConfiguration
    ) throws(BasaltError) -> (model: Flux3KleinModel, report: ImageStrictLoadReport) {
        let model = Flux3KleinModel(config)
        let (weightDir, rawTensors, sourcePath) = try loadTransformerTensors(in: directory)
        let sanitized = Flux3KleinSanitizer.sanitizeTransformerWeights(rawTensors, config: config)
        try installQuantizationIfPresent(
            in: [weightDir, directory],
            sanitized: sanitized,
            into: model,
            remapPath: Flux3KleinSanitizer.mapQuantizationModulePath
        )
        let expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try MediaDiTStrictLoader.applyStrictUpdate(
            expected: expected,
            sanitized: sanitized,
            into: model,
            path: sourcePath,
            tag: "flux3_klein"
        )
        let report = ImageStrictLoadReport(
            checkpointKeyCount: rawTensors.count,
            modelParameterCount: expected.count,
            loadedParameterCount: sanitized.count,
            transposedConv2dCount: 0,
            componentPaths: [sourcePath]
        )
        return (model, report)
    }

    package static func installQuantizationIfPresent(
        in directories: [URL],
        sanitized: [String: MLXArray],
        into model: Module,
        remapPath: (String) -> String
    ) throws(BasaltError) {
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        for dir in directories {
            if let manifest = try MACaQNativeLoader.manifest(in: dir) {
                var mapped: [String: MACaQLayerSpec] = [:]
                mapped.reserveCapacity(manifest.modules.count)
                for (rawPath, spec) in manifest.modules {
                    let clean = remapPath(rawPath)
                    if let target = named[clean], target is Linear || target is SwitchLinear {
                        mapped[clean] = spec
                    }
                }
                if !mapped.isEmpty {
                    try MACaQNativeLoader.install(mapped, in: model)
                    return
                }
            }
        }
        let scaleKeys = Set(sanitized.keys.filter { $0.hasSuffix(".scales") })
        guard !scaleKeys.isEmpty else { return }
        if try installPerLayerQuantization(in: directories, scaleKeys: scaleKeys, sanitized: sanitized, into: model) {
            return
        }
        try installInferredQuantization(sanitized: sanitized, into: model)
    }
}

extension Flux3KleinLoader {
    private static func isRealFlux3ConfigJSON(_ json: [String: Any]) -> Bool {
        let modelType = (json["model_type"] as? String)?.lowercased() ?? ""
        let className = (json["_class_name"] as? String)?.lowercased() ?? ""
        let isDiffusers = Flux3KleinConfiguration.supportedModelTypes.contains(modelType)
            || className == "flux3transformer2dmodel"
        if isDiffusers && (json["joint_attention_dim"] != nil || json["flow_map"] != nil || json["axes_dims_rope"] != nil) {
            return true
        }
        if let dit = json["dit"] as? [String: Any] {
            let modelName = (json["model"] as? String)?.lowercased() ?? ""
            if modelName.contains("flux-3") || modelName.contains("flux3")
                || dit["depth_single"] != nil || dit["axes_dim"] != nil {
                return true
            }
        }
        return false
    }

    private static func hasRealFlux3ShardKeys(in directory: URL) -> Bool {
        let shardDirs = [directory.appending(component: "transformer"), directory]
        for dir in shardDirs {
            for shard in MediaDiTStrictLoader.safetensorsFiles(in: dir) where shard.lastPathComponent != "ae.safetensors" {
                guard Flux3KleinConfiguration.isContainedOrHubBlob(shard, under: directory) else { continue }
                let resolved = shard.resolvingSymlinksInPath()
                let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
                if case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size),
                   Flux3KleinSanitizer.hasRealFlux3Keys(header.tensors.keys) {
                    return true
                }
            }
        }
        return false
    }

    private static func isFlux3EngineTarget(in directory: URL) -> Bool {
        for candidate in [directory.appending(component: "config.json"), directory.appending(path: "transformer/config.json")] {
            guard Flux3KleinConfiguration.isContainedOrHubBlob(candidate, under: directory),
                  ImageStrictWeightLoader.isRegularFile(candidate),
                  let data = try? Data(contentsOf: candidate.resolvingSymlinksInPath()),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                continue
            }
            if isRealFlux3ConfigJSON(json) {
                return true
            }
            let modelType = (json["model_type"] as? String)?.lowercased() ?? ""
            let className = (json["_class_name"] as? String)?.lowercased() ?? ""
            if Flux3KleinConfiguration.supportedModelTypes.contains(modelType) || className == "flux3transformer2dmodel" {
                return true
            }
        }
        return false
    }

    private static func loadTransformerTensors(
        in directory: URL
    ) throws(BasaltError) -> (weightDir: URL, tensors: [String: MLXArray], sourcePath: String) {
        let tfSub = directory.appending(component: "transformer")
        if MediaDiTStrictLoader.hasCheckpointFiles(in: tfSub) {
            let (raw, path) = try MediaDiTStrictLoader.loadDirectoryTensors(in: tfSub, tag: "flux3_klein")
            return (tfSub, raw, path)
        }
        let singleModel = directory.appending(component: "model.safetensors")
        if ImageStrictWeightLoader.isRegularFile(singleModel) {
            do {
                let raw = try MLX.loadArrays(url: singleModel)
                return (directory, raw, singleModel.path)
            } catch {
                throw .weightsCorrupted(path: singleModel.path, reason: "flux3_klein: \(error.localizedDescription)")
            }
        }
        let (raw, path) = try MediaDiTStrictLoader.loadDirectoryTensors(in: directory, tag: "flux3_klein")
        return (directory, raw, path)
    }
}

extension Flux3KleinLoader {
    private static func installPerLayerQuantization(
        in directories: [URL],
        scaleKeys: Set<String>,
        sanitized: [String: MLXArray],
        into model: Module
    ) throws(BasaltError) -> Bool {
        let globalScaleKeys = Set(sanitized.keys.filter { $0.hasSuffix(".global_scale") })
        for dir in directories {
            let cfgURL = dir.appending(component: "config.json")
            guard ImageStrictWeightLoader.isRegularFile(cfgURL),
                  let data = try? Data(contentsOf: cfgURL.resolvingSymlinksInPath()),
                  let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                  json["quantization"] != nil || json["quantization_config"] != nil,
                  let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: data),
                  let perLayer = base.perLayerQuantization else {
                continue
            }
            try MACaQNativeLoader.installUntouchedQuantized(
                perLayer: perLayer,
                scaleKeys: scaleKeys,
                globalScaleKeys: globalScaleKeys,
                in: model
            )
            return true
        }
        return false
    }

    private static func installInferredQuantization(
        sanitized: [String: MLXArray],
        into model: Module
    ) throws(BasaltError) {
        var updates: [(String, Module)] = []
        for (path, leaf) in model.leafModules().flattened() where !(leaf is Quantized) {
            guard let scales = sanitized["\(path).scales"],
                  let weight = sanitized["\(path).weight"],
                  weight.dtype == .uint32,
                  weight.ndim == 2,
                  scales.ndim == 2 else {
                continue
            }
            let hasBiases = sanitized["\(path).biases"] != nil
            let hasGlobalScale = sanitized["\(path).global_scale"] != nil
            let inFeatures: Int?
            if let lin = leaf as? Linear {
                inFeatures = lin.weight.dim(1)
            } else if let emb = leaf as? Embedding {
                inFeatures = emb.weight.dim(1)
            } else {
                inFeatures = nil
            }
            guard let inFeatures,
                  let spec = inferQuantSpec(
                      inFeatures: inFeatures,
                      packedCols: weight.dim(1),
                      scaleCols: scales.dim(1),
                      hasBiases: hasBiases,
                      hasGlobalScale: hasGlobalScale
                  ) else {
                continue
            }
            let quantSpec = BaseConfiguration.Quantization(groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode)
            if let replacement = BaseConfiguration.PerLayerQuantization.quantizedReplacement(
                for: leaf,
                spec: quantSpec,
                hasGlobalScale: hasGlobalScale
            ) {
                updates.append((path, replacement))
            }
        }
        guard !updates.isEmpty else { return }
        try FlintModel.applyLeafModuleUpdatesChecked(updates, in: model)
    }

    private static func inferQuantSpec(
        inFeatures: Int,
        packedCols: Int,
        scaleCols: Int,
        hasBiases: Bool,
        hasGlobalScale: Bool
    ) -> (bits: Int, groupSize: Int, mode: QuantizationMode)? {
        guard inFeatures > 0, scaleCols > 0, packedCols > 0,
              inFeatures.isMultiple(of: scaleCols) else {
            return nil
        }
        let groupSize = inFeatures / scaleCols
        let totalBits = packedCols * 32
        guard totalBits.isMultiple(of: inFeatures) else { return nil }
        let bits = totalBits / inFeatures
        guard [2, 3, 4, 6, 8].contains(bits) else { return nil }
        let mode: QuantizationMode
        if hasBiases {
            mode = .affine
        } else if hasGlobalScale || (bits == 4 && groupSize == 16) {
            mode = .nvfp4
        } else if bits == 4 && groupSize == 32 {
            mode = .mxfp4
        } else if bits == 8 && groupSize == 32 {
            mode = .mxfp8
        } else {
            mode = .affine
        }
        return (bits, groupSize, mode)
    }
}
