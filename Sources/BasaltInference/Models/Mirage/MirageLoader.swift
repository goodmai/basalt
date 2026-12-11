import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

struct MirageByteTokenizer: MLXLMCommon.Tokenizer {
    let vocabSize: Int
    let bosId: Int
    let eosId: Int
    let padId: Int

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        let cap = max(1, vocabSize)
        let encoded = text.utf8.map { Int($0) % cap }
        guard addSpecialTokens, (0 ..< cap).contains(bosId) else { return encoded }
        return [bosId] + encoded
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        let specials: Set<Int> = skipSpecialTokens ? [padId, eosId, bosId] : []
        let bytes = tokenIds.compactMap { id -> UInt8? in
            guard id >= 0, id < max(1, vocabSize), !specials.contains(id) else { return nil }
            return UInt8(id & 0xFF)
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    func convertTokenToId(_ token: String) -> Int? {
        if token == bosToken { return bosId }
        if token == eosToken { return eosId }
        if token == unknownToken { return padId }
        return nil
    }

    func convertIdToToken(_ id: Int) -> String? {
        guard id >= 0, id < max(1, vocabSize) else { return nil }
        if id == bosId { return bosToken }
        if id == eosId { return eosToken }
        if id == padId { return unknownToken }
        return String(decoding: [UInt8(id & 0xFF)], as: UTF8.self)
    }

    var bosToken: String? { "<bos>" }
    var eosToken: String? { "<eos>" }
    var unknownToken: String? { "<pad>" }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        let text = messages.compactMap { $0["content"] as? String }.joined(separator: "\n")
        return encode(text: text, addSpecialTokens: true)
    }
}

struct MirageInputProcessor: UserInputProcessor {
    let tokenizer: any MLXLMCommon.Tokenizer
    let canvas: Int
    let bosId: Int

    func prepare(input: UserInput) async throws -> LMInput {
        let messages = DefaultMessageGenerator().generate(from: input)
        let tokens: [Int]
        do {
            tokens = try tokenizer.applyChatTemplate(
                messages: messages, tools: input.tools, additionalContext: input.additionalContext)
        } catch MLXLMCommon.TokenizerError.missingChatTemplate {
            let prompt = messages.compactMap { $0["content"] as? String }.joined(separator: "\n\n")
            tokens = tokenizer.encode(text: prompt, addSpecialTokens: true)
        }
        let nonEmpty = tokens.isEmpty ? [bosId] : tokens
        let tokenArray = MLXArray(nonEmpty.map(Int32.init))
        guard let firstImage = input.images.first else {
            return LMInput(tokens: tokenArray)
        }
        let processed = MediaProcessing.apply(try firstImage.asCIImage(), processing: input.processing)
        let rgb = try ImageCanvas.rgb(processed, width: canvas, height: canvas).asType(.float32) / 255.0
        return LMInput(
            text: .init(tokens: tokenArray),
            image: .init(pixels: rgb.expandedDimensions(axis: 0))
        )
    }
}

package enum MirageLoader {
    private static let supportedTypes = Set(MirageConfiguration.supportedModelTypes.map { $0.lowercased() })

    package static func loadContainer(from directory: URL) async throws -> ModelContainer? {
        guard let rootCfg = ModelCache.config(at: directory),
              let rawType = rootCfg["model_type"] as? String,
              supportedTypes.contains(rawType.lowercased()) else {
            return nil
        }
        let cfgURL = directory.appending(component: "config.json")
        let data = try Data(contentsOf: cfgURL)
        let config = try JSONDecoder.json5().decode(MirageConfiguration.self, from: data).validated()
        let model = MirageModel(config)
        let shards = safetensorsFiles(in: directory)
        guard !shards.isEmpty else {
            throw BasaltError.weightsCorrupted(path: directory.path, reason: "no .safetensors shards found for mirage")
        }
        let quantized = try installQuantizationIfPresent(in: directory, model: model, shards: shards)
        var merged: [String: MLXArray] = [:]
        for shard in shards {
            let arrays = try MLX.loadArrays(url: shard.resolvingSymlinksInPath())
            for (k, v) in arrays { merged[k] = v }
        }
        let sanitized = model.sanitize(weights: merged)
        try model.update(
            parameters: ModuleParameters.unflattened(sanitized),
            verify: quantized ? .noUnusedKeys : .all
        )
        eval(model)
        let tokenizer = try await resolveTokenizer(in: directory, config: config, vocabSize: model.vocabularySize)
        let processor = MirageInputProcessor(
            tokenizer: tokenizer,
            canvas: config.architecture.canvas,
            bosId: config.architecture.bos
        )
        let context = ModelContext(
            configuration: ModelConfiguration(directory: directory),
            model: model,
            processor: processor,
            tokenizer: tokenizer
        )
        return ModelContainer(context: context)
    }

    static func safetensorsFiles(in directory: URL) -> [URL] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        return names
            .filter { $0.hasSuffix(".safetensors") && !$0.hasPrefix(".") }
            .sorted()
            .map { directory.appending(component: $0) }
    }

    private static func resolveTokenizer(
        in directory: URL,
        config: MirageConfiguration,
        vocabSize: Int
    ) async throws -> any MLXLMCommon.Tokenizer {
        let tokenizerURL = directory.appending(component: "tokenizer.json")
        if FileManager.default.fileExists(atPath: tokenizerURL.path) {
            return try await DefaultTokenizerLoader().load(from: directory)
        }
        return MirageByteTokenizer(
            vocabSize: vocabSize,
            bosId: config.architecture.bos,
            eosId: config.architecture.eos,
            padId: config.architecture.pad
        )
    }

    private static func installQuantizationIfPresent(
        in directory: URL,
        model: MirageModel,
        shards: [URL]
    ) throws -> Bool {
        if let manifest = try MACaQNativeLoader.manifest(in: directory) {
            try MACaQNativeLoader.install(manifest.modules, in: model)
            return true
        }
        let cfgURL = directory.appending(component: "config.json")
        guard let data = try? Data(contentsOf: cfgURL),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              json["quantization"] != nil || json["quantization_config"] != nil,
              let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: data),
              let perLayer = base.perLayerQuantization else {
            return false
        }
        var scaleKeys: Set<String> = []
        for shard in shards {
            let resolved = shard.resolvingSymlinksInPath()
            let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
            if case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size) {
                scaleKeys.formUnion(header.tensors.keys.filter { $0.hasSuffix(".scales") })
            }
        }
        try MACaQNativeLoader.installUntouchedQuantized(perLayer: perLayer, scaleKeys: scaleKeys, in: model)
        return true
    }
}
